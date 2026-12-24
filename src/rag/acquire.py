"""Document acquisition for the RAG knowledge base.

* `fetch_url`   – polite HTTP GET with retries and a per-source status record (never silently ignores failures).
* PubMed Central via the official NCBI E-utilities (esearch + efetch, JATS XML full text, open-access subset): structured text with
  title/authors/journal/year/DOI/licence and section headings, ready for citation. Set NCBI_API_KEY / NCBI_EMAIL in .env for higher rate limits.
Which articles are fetched is decided by the live PMC search at run time; nothing is hard-coded or invented."""
from __future__ import annotations
import hashlib
import os
import time
import xml.etree.ElementTree as ET

import requests

UA = {"User-Agent": "DermaVisionAI-research-ingest/1.0 (educational project)"}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SKIP_TAGS = {"ref-list", "fig", "table-wrap", "supplementary-material", "ack", "app-group", "fn-group", "glossary"}


def fetch_url(url: str, retries: int = 3, timeout: int = 45, pause: float = 1.0) -> dict:
    """Returns {ok, http, content_type, bytes, content, error}. Retries on network errors and 5xx/429."""
    last = {"ok": False, "http": None, "error": "not attempted"}
    for i in range(1, retries + 1):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            last = {"ok": r.status_code == 200, "http": r.status_code, "content_type": r.headers.get("content-type", ""), "bytes": len(r.content), "content": r.content, "error": None if r.status_code == 200 else f"HTTP {r.status_code}"}
            if r.status_code < 500 and r.status_code != 429:
                return last
        except requests.RequestException as e:
            last = {"ok": False, "http": None, "error": f"{type(e).__name__}: {str(e)[:140]}"}
        time.sleep(pause * i)
    return last


def _params(extra: dict) -> dict:
    p = {"tool": "DermaVisionAI", **extra}
    if os.getenv("NCBI_EMAIL"): p["email"] = os.getenv("NCBI_EMAIL")
    if os.getenv("NCBI_API_KEY"): p["api_key"] = os.getenv("NCBI_API_KEY")
    return p


def pmc_search(term: str, retmax: int = 20, open_access_only: bool = True, timeout: int = 20) -> list[str]:
    q = f'({term}) AND "open access"[filter]' if open_access_only else term
    r = requests.get(f"{EUTILS}/esearch.fcgi", params=_params({"db": "pmc", "term": q, "retmax": retmax, "retmode": "json", "sort": "relevance"}), headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.json()["esearchresult"].get("idlist", [])


def pmc_fetch_xml(pmc_ids: list[str], timeout: int = 60) -> str:
    r = requests.post(f"{EUTILS}/efetch.fcgi", data=_params({"db": "pmc", "id": ",".join(pmc_ids), "retmode": "xml"}), headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.text


def _txt(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _body_text(el, depth: int = 0) -> list[str]:
    """Flatten JATS <sec>/<p> into '## heading' + paragraphs, skipping figures, tables, references."""
    out = []
    for ch in el:
        tag = ch.tag.split("}")[-1]
        if tag in SKIP_TAGS: continue
        if tag == "sec":
            ti = ch.find("title")
            if ti is not None and _txt(ti): out.append("## " + _txt(ti))
            out += _body_text(ch, depth + 1)
        elif tag == "p":
            t = _txt(ch)
            if t: out.append(t)
        elif tag in ("list", "disp-quote", "boxed-text"):
            out += _body_text(ch, depth + 1)
        elif tag == "list-item":
            t = _txt(ch)
            if t: out.append(t)
    return out


def parse_jats(xml_text: str) -> list[dict]:
    """Parse an efetch PMC response (one or many <article>) into [{id,title,publisher,url,journal,year,doi,authors,license,text}]."""
    root = ET.fromstring(xml_text)
    arts = root.findall(".//article") if root.tag != "article" else [root]
    docs = []
    for a in arts:
        ids = {i.get("pub-id-type"): (i.text or "").strip() for i in a.findall(".//front/article-meta/article-id")}
        pmcid = ids.get("pmcid") or ("PMC" + ids["pmc"] if ids.get("pmc") else "")
        pmcid = pmcid if pmcid.startswith("PMC") else ("PMC" + pmcid if pmcid else "")
        meta = a.find(".//front/article-meta")
        title = _txt(meta.find(".//title-group/article-title")) if meta is not None else ""
        auth = []
        for c in a.findall(".//contrib-group/contrib[@contrib-type='author']")[:4]:
            n = c.find("name"); auth.append(f"{_txt(n.find('surname'))} {_txt(n.find('given-names'))[:1]}".strip() if n is not None else _txt(c))
        year = next((_txt(y) for y in a.findall(".//pub-date/year")), "")
        lic = a.find(".//permissions/license")
        lic_txt = ""
        if lic is not None:      # keep the licence URL(s) AND the whole text: a restriction can appear in either one
            urls = [lic.get("{http://www.w3.org/1999/xlink}href") or ""] + [_txt(r) for r in lic.iter() if r.tag.endswith("license_ref")]
            lic_txt = " | ".join(x for x in [*urls, _txt(lic)] if x)[:3000]
        parts = []
        ab = a.find(".//front/article-meta/abstract")
        if ab is not None: parts += ["## Abstract"] + _body_text(ab) if ab.find("sec") is not None else ["## Abstract", _txt(ab)]
        body = a.find("body")
        if body is not None: parts += _body_text(body)
        text = "\n\n".join(p for p in parts if p.strip())
        if not (pmcid and title and len(text.split()) > 100):      # nothing usable (e.g. no full text): skip, never fabricate
            continue
        docs.append({"id": f"pmc-{pmcid}", "title": title, "publisher": "PubMed Central", "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                     "journal": _txt(a.find(".//journal-title")), "year": year, "doi": ids.get("doi", ""), "authors": ", ".join(auth) + (" et al." if len(a.findall(".//contrib-group/contrib[@contrib-type='author']")) > 4 else ""),
                     "license": lic_txt, "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()})
    return docs


def acquire_pmc(term: str, retmax: int = 20, batch: int = 5, pause: float = 0.4, timeout: int = 20) -> tuple[list[dict], dict]:
    """Search + fetch + parse. Returns (documents, report). Network timeouts are bounded."""
    ids = pmc_search(term, retmax, timeout=timeout)
    docs, rep = [], {"term": term, "ids_found": ids, "fetched": 0, "parsed_with_fulltext": 0}
    for i in range(0, len(ids), batch):
        xml = pmc_fetch_xml(ids[i:i + batch], timeout=max(timeout, 30)); rep["fetched"] += len(ids[i:i + batch]); docs += parse_jats(xml); time.sleep(pause)
    rep["parsed_with_fulltext"] = len(docs)
    return docs, rep
