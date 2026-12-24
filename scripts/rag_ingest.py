#!/usr/bin/env python
"""Build/update the medical RAG index from configured public sources and reviewed local files.

Default embeddings are multilingual Sentence Transformers. To use the explicit
lexical-only fallback, pass --embedder hashing. Hashing is not cross-lingual.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import KB  # noqa: E402
from src.rag import acquire  # noqa: E402
from src.rag.embeddings import get_embedder  # noqa: E402
from src.rag.processing import clean_text, extract_html, extract_pdf, html_metadata  # noqa: E402
from src.rag.store import KnowledgeBase  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("ingest")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default=None, help="sbert[:model] (default multilingual) | hashing (lexical-only, not cross-lingual)")
    parser.add_argument("--rebuild", action="store_true", help="start a new index with the chosen embedder")
    parser.add_argument("--resume", action="store_true", help="resume from knowledge_base/ingest_state.json and saved raw documents")
    parser.add_argument("--refresh-sources", action="store_true", help="ignore completed-source checkpoints and fetch configured sources again")
    parser.add_argument("--no-semantic", action="store_true", help="use structure-based chunks instead of semantic chunking")
    parser.add_argument("--pmc-query", action="append", default=[], help="override/add a PubMed Central query; may be repeated")
    parser.add_argument("--pmc-max", type=int, help="maximum open-access PMC articles per query")
    parser.add_argument("--no-pmc", action="store_true", help="skip PMC searches")
    parser.add_argument("--no-web", action="store_true", help="ingest only reviewed files in knowledge_base/local")
    parser.add_argument("--min-words", type=int, default=150, help="minimum readable words required from HTML/PDF sources")
    parser.add_argument("--http-timeout", type=int, default=12, help="per-request timeout in seconds (default: 12)")
    parser.add_argument("--http-retries", type=int, default=1, help="retries for configured HTML/PDF sources (default: 1)")
    return parser.parse_args()


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)[:120] or "source"


def _license_key(value: str) -> str:
    """Normalize common license URLs and labels without guessing missing rights."""
    raw = str(value or "").strip().lower()
    raw = raw.replace("https://creativecommons.org/licenses/", "cc:")
    raw = raw.replace("http://creativecommons.org/licenses/", "cc:")
    raw = raw.replace("https://creativecommons.org/publicdomain/zero/", "cc0:")
    raw = raw.replace("http://creativecommons.org/publicdomain/zero/", "cc0:")
    return raw.replace("/", " ").replace("_", "-").replace("–", "-").strip()


def _allows_adaptation_license(value: str) -> bool:
    """Only accept explicit licenses that permit derivative/adapted text chunks.

    NoDerivatives (ND), unknown, and absent licenses are not accepted for a
    transformed RAG corpus. NonCommercial licenses are acceptable for this
    educational non-commercial project, subject to the source's attribution.
    """
    lic = _license_key(value)
    if not lic:
        return False
    compact = " ".join(lic.replace(":", " ").split())
    if "public domain" in compact or "cc0" in compact or "cc 0" in compact:
        return True
    # Any NoDerivatives variant prohibits creating transformed text chunks.
    if re.search(r"no[\s\-]*deriv", compact) or "nd" in re.split(r"[^a-z0-9]+", compact):
        return False
    # Accept explicit Creative Commons Attribution-family licenses only.
    return any(marker in compact for marker in ("cc by", "creative commons attribution"))


def _source_ingest_policy(source: dict) -> str:
    return str(source.get("ingest_policy", "require_explicit_adaptation_license")).strip().lower()


def _atomic_json(path: Path, payload: dict) -> None:
    """Write a JSON checkpoint atomically so an interrupted Colab session cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _fingerprint(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_pdf_bytes(content: bytes) -> tuple[str, str]:
    """Extract a PDF without retaining it until its reuse policy is approved."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(content)
        tmp.flush()
        return extract_pdf(Path(tmp.name))


def main() -> int:
    args = parse_args()
    if args.min_words < 1:
        raise SystemExit("--min-words must be >= 1")
    if args.pmc_max is not None and args.pmc_max < 1:
        raise SystemExit("--pmc-max must be >= 1")
    if args.http_timeout < 1 or args.http_retries < 1:
        raise SystemExit("--http-timeout and --http-retries must be >= 1")
    if args.rebuild and args.resume:
        raise SystemExit("Use either --rebuild or --resume, not both.")

    # Never silently switch a multilingual semantic index to hashing.
    try:
        emb = get_embedder(args.embedder, allow_fallback=False)
    except Exception as exc:
        raise SystemExit(
            f"Embedding model unavailable: {exc}\n"
            "Install the requirements and make the multilingual model available, or explicitly use --embedder hashing "
            "for a lexical-only index (Arabic-to-English semantic retrieval will not be available)."
        )

    index_dir = KB / "index"
    kb = KnowledgeBase(index_dir)
    if kb.exists and not args.rebuild:
        try:
            kb.load()
        except Exception as exc:
            raise SystemExit(f"Existing RAG index is invalid: {type(exc).__name__}: {exc}. Back it up and use --rebuild only after review.")
        current = kb.manifest.get("embedder")
        if current != emb.name:
            raise SystemExit(f"Existing index uses {current}; selected embedder is {emb.name}. Pass --rebuild only if an index migration is intended.")
    elif args.rebuild:
        # The existing directory is not deleted up front. It is only replaced after
        # a successful ingestion and save, avoiding destructive failure on network errors.
        kb = KnowledgeBase(index_dir)

    (KB / "raw").mkdir(parents=True, exist_ok=True)
    (KB / "local").mkdir(parents=True, exist_ok=True)
    cfg = _read_yaml(KB / "sources.yaml")
    state_path = KB / "ingest_state.json"
    if args.resume and state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"Ingestion checkpoint is unreadable: {type(exc).__name__}: {exc}")
        if state.get("embedder") != emb.name:
            raise SystemExit(f"Checkpoint uses {state.get('embedder')}; selected embedder is {emb.name}. Back it up and use --refresh-sources only after reviewing the index.")
    else:
        state = {"version": 1, "embedder": emb.name, "completed": {}, "pmc_queries": {}}
    if args.rebuild:
        state = {"version": 1, "embedder": emb.name, "completed": {}, "pmc_queries": {}}

    report = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "embedder": emb.name,
        "multilingual": bool(getattr(emb, "multilingual", False)),
        "semantic_chunking": not args.no_semantic,
        "resume_enabled": bool(args.resume),
        "sources": {},
        "notes": ["Only documents successfully fetched or read locally are added. No source is assumed available from its URL alone.",
                  "Per-document checkpoints are saved after each successful index commit. Resume skips unchanged, already-indexed sources."]
    }
    report_path = KB / "ingest_report.json"

    def write_report():
        report["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _atomic_json(report_path, report)

    def record(source_id: str, **details):
        report["sources"][source_id] = details
        write_report()
        log.info("%s: %s", source_id, {k: v for k, v in details.items() if k in ("status", "http", "words", "chunks", "error")})

    def indexed(source_id: str) -> bool:
        return any(chunk.get("source_id") == source_id for chunk in kb.chunks)

    def completed(key: str, fingerprint: str, source_id: str, raw_path: Path) -> bool:
        item = state.get("completed", {}).get(key, {})
        return (args.resume and not args.refresh_sources and item.get("status") == "ingested"
                and item.get("fingerprint") == fingerprint and indexed(source_id) and raw_path.is_file())

    def checkpoint(key: str, fingerprint: str, source_id: str, raw_path: Path, chunks_added: int, details: dict):
        # Persist the vector index first, then the checkpoint. A crash between the two
        # causes at most a safe re-processing of this source on the next run.
        if kb.chunks and not args.rebuild:
            kb.save()
        state.setdefault("completed", {})[key] = {
            "status": "ingested", "fingerprint": fingerprint, "source_id": source_id,
            "chunks": int(chunks_added), "raw_file": str(raw_path.relative_to(KB)),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **details,
        }
        _atomic_json(state_path, state)
        write_report()

    if not args.no_web:
        for source in cfg.get("sources", []):
            sid = str(source.get("id", "")).strip()
            url = str(source.get("url", "")).strip()
            if not sid or not url:
                record(sid or "invalid-source", status="invalid_configuration", error="source requires non-empty id and url")
                continue
            policy = _source_ingest_policy(source)
            if policy == "metadata_only":
                record(sid, status="skipped_license_policy", url=url, title=source.get("title"), publisher=source.get("publisher"),
                       license_policy=policy,
                       reason="Source terms do not permit copying/republication into a derivative knowledge-base corpus without permission.")
                continue
            if policy not in {"nci_text_reuse", "require_explicit_adaptation_license"}:
                record(sid, status="skipped_license_policy", url=url, title=source.get("title"), publisher=source.get("publisher"),
                       license_policy=policy,
                       reason="No approved ingestion policy is configured for this source.")
                continue

            suffix = ".pdf" if str(source.get("type", "html")).lower() == "pdf" else ".html"
            raw_path = KB / "raw" / f"{_safe_id(sid)}{suffix}"
            fingerprint = _fingerprint({"id": sid, "url": url, "type": suffix, "policy": policy})
            if completed(f"source:{sid}", fingerprint, sid, raw_path):
                record(sid, status="skipped_resume", url=url, title=source.get("title"),
                       chunks=state["completed"][f"source:{sid}"].get("chunks", 0),
                       raw_file=str(raw_path.relative_to(KB)), note="unchanged source already committed to the current index")
                continue

            from_checkpoint = bool(args.resume and not args.refresh_sources and raw_path.is_file())
            if from_checkpoint:
                content = raw_path.read_bytes()
                result = {"ok": True, "http": None, "bytes": len(content), "content": content, "content_type": "checkpoint"}
            else:
                result = acquire.fetch_url(url, retries=args.http_retries, timeout=args.http_timeout)
            if not result.get("ok"):
                record(sid, status="fetch_failed", http=result.get("http"), error=result.get("error") or "request failed", url=url)
                continue

            retrieved = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            if suffix == ".pdf":
                # PDFs require a declared source-level reuse policy because page
                # metadata alone is not reliable enough to infer derivative rights.
                title, extracted = extract_pdf_bytes(result["content"])
                page_meta = {}
            else:
                html = result["content"].decode("utf-8", "replace")
                title, extracted = extract_html(html)
                page_meta = html_metadata(html)
            observed_license = page_meta.get("license") or source.get("license") or ""
            if policy == "require_explicit_adaptation_license" and not _allows_adaptation_license(observed_license):
                record(sid, status="skipped_license_unverified", http=result.get("http"), bytes=result.get("bytes"),
                       url=url, observed_license=observed_license,
                       reason="No explicit license permitting adaptation/derivative text chunks was detected; content was not stored or indexed.")
                continue
            # Persist raw bytes only after the reuse policy is accepted. If the
            # session stops while extracting or embedding, --resume can continue offline.
            if not from_checkpoint:
                raw_path.write_bytes(result["content"])
            text = clean_text(extracted)
            words = len(text.split())
            if words < args.min_words:
                record(sid, status="too_little_text", http=result.get("http"), bytes=result.get("bytes"), words=words,
                       url=url, raw_file=str(raw_path.relative_to(KB)), error="page returned too little readable text; likely a block, paywall, or non-article page")
                continue
            meta = {
                **source,
                "id": sid,
                "title": title or source.get("title") or sid,
                "publisher": source.get("publisher", ""),
                "url": page_meta.get("canonical_url") or url,
                "retrieved_at": retrieved,
                "source_type": suffix.lstrip("."),
                "sha256": hashlib.sha256(result["content"]).hexdigest(),
                "license": (page_meta.get("license") or source.get("license") or
                            ("NCI text reuse policy; attribution required; graphics excluded" if policy == "nci_text_reuse" else
                             "not-stated; do not redistribute without review")),
                "license_policy": policy,
            }
            if page_meta.get("author"):
                meta.setdefault("authors", page_meta["author"])
            if page_meta.get("published"):
                meta.setdefault("published", page_meta["published"])
            try:
                chunks_added = kb.add_document(text, meta, emb, semantic=not args.no_semantic)
                record(sid, status="ingested" if chunks_added else "duplicate_or_empty", http=result.get("http"), bytes=result.get("bytes"),
                       words=words, chunks=chunks_added, url=meta["url"], title=meta["title"], license=meta["license"],
                       sha256=meta["sha256"], raw_file=str(raw_path.relative_to(KB)), resumed_from_raw=from_checkpoint)
                if chunks_added:
                    checkpoint(f"source:{sid}", fingerprint, sid, raw_path, chunks_added,
                               {"url": meta["url"], "license": meta["license"], "sha256": meta["sha256"]})
            except Exception as exc:
                record(sid, status="processing_failed", http=result.get("http"), words=words, url=url, error=f"{type(exc).__name__}: {str(exc)[:240]}")

        queries = args.pmc_query or ([] if args.no_pmc else cfg.get("pmc_queries", []))
        pmc_max = args.pmc_max or (15 if args.pmc_query else int(cfg.get("pmc_max_per_query", 6)))
        for term in queries:
            query_id = f"pmc-query:{term}"
            cached_query = state.get("pmc_queries", {}).get(term, {})
            if args.resume and not args.refresh_sources and cached_query.get("ids"):
                ids = list(cached_query["ids"])
                query_origin = "checkpoint"
            else:
                try:
                    ids = acquire.pmc_search(term, retmax=pmc_max, timeout=max(args.http_timeout, 12))
                    state.setdefault("pmc_queries", {})[term] = {"ids": ids, "searched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                    _atomic_json(state_path, state)
                    query_origin = "live_search"
                except Exception as exc:
                    record(query_id, status="fetch_failed", error=f"{type(exc).__name__}: {str(exc)[:240]}")
                    continue

            successful = 0
            processed = 0
            for pmc_numeric_id in ids:
                pmcid = str(pmc_numeric_id).strip()
                pmcid = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
                doc_id = f"pmc-{pmcid}"
                raw_path = KB / "raw" / f"{_safe_id(doc_id)}.json"
                fingerprint = _fingerprint({"id": doc_id, "query": term, "collection": "PMC Open Access"})
                if completed(doc_id, fingerprint, doc_id, raw_path):
                    record(doc_id, status="skipped_resume", query=term,
                           chunks=state["completed"][doc_id].get("chunks", 0), raw_file=str(raw_path.relative_to(KB)))
                    processed += 1
                    continue

                try:
                    if args.resume and not args.refresh_sources and raw_path.is_file():
                        doc = json.loads(raw_path.read_text(encoding="utf-8"))
                        doc_origin = "checkpoint_raw"
                    else:
                        xml = acquire.pmc_fetch_xml([str(pmc_numeric_id)], timeout=max(args.http_timeout, 30))
                        parsed = acquire.parse_jats(xml)
                        doc = next((item for item in parsed if item.get("id") == doc_id), None)
                        if doc is None and parsed:
                            doc = parsed[0]
                        doc_origin = "live_fetch"
                    if not doc:
                        record(doc_id, status="no_usable_fulltext", query=term,
                               url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                               reason="PMC returned no parseable full-text article; no document was indexed.")
                        processed += 1
                        continue
                    if not _allows_adaptation_license(doc.get("license", "")):
                        record(doc.get("id", doc_id), status="skipped_license_unverified", url=doc.get("url"),
                               title=doc.get("title"), license=doc.get("license", ""), query=term,
                               reason="PMC article did not provide an explicit license permitting derivative text chunks.")
                        processed += 1
                        continue
                    if doc_origin == "live_fetch":
                        raw_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
                    meta = {**doc, "source_type": "pmc-jats", "retrieved_at": doc.get("retrieved_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                    chunks_added = kb.add_document(doc["text"], meta, emb, semantic=not args.no_semantic)
                    record(doc_id, status="ingested" if chunks_added else "duplicate_or_empty", words=len(doc["text"].split()), chunks=chunks_added,
                           url=doc["url"], title=doc["title"], doi=doc.get("doi"), license=doc.get("license"), query=term,
                           raw_file=str(raw_path.relative_to(KB)), resumed_from_raw=(doc_origin == "checkpoint_raw"))
                    if chunks_added:
                        checkpoint(doc_id, fingerprint, doc_id, raw_path, chunks_added,
                                   {"url": doc["url"], "license": doc.get("license", ""), "doi": doc.get("doi", "")})
                    successful += int(chunks_added > 0)
                    processed += 1
                    time.sleep(0.35)
                except Exception as exc:
                    record(doc_id, status="processing_failed", query=term, error=f"{type(exc).__name__}: {str(exc)[:240]}")
                    processed += 1
            record(query_id, status="searched", ids_found=len(ids), parsed_with_fulltext=processed,
                   ingested=successful, query=term, query_origin=query_origin)

    # Reviewed local references are always available as an offline ingestion path.
    for file_path in sorted((KB / "local").glob("*")):
        suffix = file_path.suffix.lower()
        if suffix not in {".pdf", ".html", ".htm", ".txt", ".md"}:
            continue
        try:
            sidecar = file_path.with_suffix(".meta.json")
            sidecar_meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
            local_source_id = f"local-{file_path.stem}"
            fingerprint = _fingerprint({"file": file_path.name, "size": file_path.stat().st_size,
                                        "mtime_ns": file_path.stat().st_mtime_ns,
                                        "sidecar": sidecar_meta})
            if completed(local_source_id, fingerprint, local_source_id, file_path):
                record(local_source_id, status="skipped_resume", local_file=file_path.name,
                       chunks=state["completed"][local_source_id].get("chunks", 0))
                continue
            if not bool(sidecar_meta.get("reviewed_for_ingestion")) or not str(sidecar_meta.get("license", "")).strip():
                record(f"local-{file_path.stem}", status="skipped_license_unverified", local_file=file_path.name,
                       reason="Add reviewed_for_ingestion=true and a non-empty license/rights note to the .meta.json sidecar after reviewing usage rights.")
                continue
            if suffix == ".pdf":
                extracted_title, extracted_text = extract_pdf(file_path)
            elif suffix in {".html", ".htm"}:
                html = file_path.read_text(encoding="utf-8", errors="replace")
                extracted_title, extracted_text = extract_html(html)
                sidecar_meta = {**html_metadata(html), **sidecar_meta}
            else:
                extracted_title, extracted_text = "", file_path.read_text(encoding="utf-8", errors="replace")
            text = clean_text(extracted_text)
            meta = {
                "id": f"local-{file_path.stem}",
                "title": sidecar_meta.get("title") or extracted_title or file_path.stem,
                "publisher": sidecar_meta.get("publisher", "local reviewed document"),
                "url": sidecar_meta.get("url", ""),
                "license": sidecar_meta.get("license") or "local document; verify usage rights",
                "source_type": suffix.lstrip("."),
                "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            for key in ("doi", "year", "journal", "authors"):
                if sidecar_meta.get(key):
                    meta[key] = sidecar_meta[key]
            chunks_added = kb.add_document(text, meta, emb, semantic=not args.no_semantic)
            record(meta["id"], status="ingested" if chunks_added else "duplicate_or_empty", words=len(text.split()), chunks=chunks_added,
                   url=meta["url"], title=meta["title"], license=meta["license"], local_file=file_path.name)
            if chunks_added:
                checkpoint(local_source_id, fingerprint, local_source_id, file_path, chunks_added,
                           {"url": meta["url"], "license": meta["license"]})
        except Exception as exc:
            record(f"local-{file_path.stem}", status="processing_failed", local_file=file_path.name,
                   error=f"{type(exc).__name__}: {str(exc)[:240]}")

    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["totals"] = {
        "chunks": len(kb.chunks),
        "sources_in_index": len({c.get("source_id") for c in kb.chunks}),
        "ingested_documents_this_run": sum(1 for item in report["sources"].values() if item.get("status") == "ingested"),
        "fetch_failures": sum(1 for item in report["sources"].values() if item.get("status") == "fetch_failed"),
        "insufficient_text": sum(1 for item in report["sources"].values() if item.get("status") == "too_little_text"),
        "skipped_license_review": sum(1 for item in report["sources"].values() if item.get("status") in ("skipped_license_policy", "skipped_license_unverified")),
    }
    write_report()
    _atomic_json(state_path, state)

    if kb.chunks:
        kb.save()
        new_chunks = sum(int(item.get("chunks", 0)) for item in report["sources"].values() if item.get("status") == "ingested")
        print(f"index saved: {len(kb.chunks)} chunks from {report['totals']['sources_in_index']} sources "
              f"({emb.name}; backend={kb.backend}; chunking={'structure+semantic' if not args.no_semantic else 'structure'}).")
        print(f"new this run: {new_chunks} chunks")
    else:
        print("No source documents were ingested; no empty vector index was created.")
    failures = {key: value for key, value in report["sources"].items() if value.get("status") in (
        "fetch_failed", "too_little_text", "processing_failed", "skipped_license_policy", "skipped_license_unverified"
    )}
    if failures:
        print("Not ingested:")
        for source_id, details in failures.items():
            print(f"  {source_id}: {details.get('status')} — {details.get('error', '')}")
    print(f"Ingest report: {KB / 'ingest_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
