"""PMC acquisition, JATS parsing and semantic chunking. The XML below is a TEST-ONLY fixture that follows the public JATS structure."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.rag import acquire
from src.rag.embeddings import HashingEmbedder
from src.rag.semantic import semantic_chunk_text, split_sentences
from src.rag.store import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]
BODY = " ".join(["Dermoscopy visualises pigment structures beneath the skin surface."] * 14)
JATS = f"""<pmc-articleset><article xmlns:xlink="http://www.w3.org/1999/xlink"><front>
<journal-meta><journal-title-group><journal-title>Test Journal of Imaging</journal-title></journal-title-group></journal-meta>
<article-meta><article-id pub-id-type="pmcid">PMC123456</article-id><article-id pub-id-type="doi">10.0000/test.1</article-id>
<title-group><article-title>A test article about dermoscopy</article-title></title-group>
<contrib-group><contrib contrib-type="author"><name><surname>Doe</surname><given-names>Jane</given-names></name></contrib></contrib-group>
<pub-date><year>2021</year></pub-date><permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"><license-p>CC BY</license-p></license></permissions>
<abstract><p>{BODY}</p></abstract></article-meta></front>
<body><sec><title>Introduction</title><p>{BODY}</p><fig><caption><p>SHOULD NOT APPEAR figure text</p></caption></fig></sec>
<sec><title>Methods</title><p>{BODY}</p><table-wrap><caption><p>SHOULD NOT APPEAR table</p></caption></table-wrap></sec></body>
<back><ref-list><ref><mixed-citation>SHOULD NOT APPEAR reference</mixed-citation></ref></ref-list></back></article>
<article><front><article-meta><article-id pub-id-type="pmcid">PMC999</article-id><title-group><article-title>No full text</article-title></title-group></article-meta></front></article></pmc-articleset>"""


def test_jats_parsing_extracts_metadata_sections_and_skips_noise():
    docs = acquire.parse_jats(JATS)
    assert len(docs) == 1, "an article without usable full text must be skipped, not fabricated"
    d = docs[0]
    assert (d["id"], d["doi"], d["year"], d["journal"]) == ("pmc-PMC123456", "10.0000/test.1", "2021", "Test Journal of Imaging")
    assert d["authors"] == "Doe J" and d["license"].startswith("https://creativecommons.org") and d["url"].endswith("/PMC123456/")
    assert "## Introduction" in d["text"] and "## Methods" in d["text"] and "## Abstract" in d["text"]
    assert "SHOULD NOT APPEAR" not in d["text"]


def test_acquire_pmc_uses_eutils_with_polite_params_and_parses(monkeypatch):
    calls = []
    class R:
        def __init__(s, j=None, t=""): s._j, s.text, s.status_code = j, t, 200
        def raise_for_status(s): pass
        def json(s): return s._j
    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(("GET", url, params)); return R({"esearchresult": {"idlist": ["123456", "999"]}})
    def fake_post(url, data=None, headers=None, timeout=None):
        calls.append(("POST", url, data)); return R(t=JATS)
    monkeypatch.setattr(acquire.requests, "get", fake_get); monkeypatch.setattr(acquire.requests, "post", fake_post); monkeypatch.setenv("NCBI_EMAIL", "me@example.org")
    docs, rep = acquire.acquire_pmc("dermoscopy melanoma", retmax=2, pause=0)
    assert rep["ids_found"] == ["123456", "999"] and rep["parsed_with_fulltext"] == 1 and docs[0]["id"] == "pmc-PMC123456"
    g = calls[0]; assert "esearch.fcgi" in g[1] and g[2]["db"] == "pmc" and 'open access"[filter]' in g[2]["term"] and g[2]["tool"] == "DermaVisionAI" and g[2]["email"] == "me@example.org"
    assert "efetch.fcgi" in calls[1][1] and calls[1][2]["id"] == "123456,999"


def test_sentence_splitter_keeps_abbreviations():
    s = split_sentences("Lesions were imaged (Fig. 2) as in Smith et al. 2020. The next sentence starts here. Another one follows.")
    assert len(s) == 3 and s[0].endswith("2020.")


def test_semantic_chunking_cuts_at_the_topic_change_and_keeps_headings():
    a = " ".join(["The pigment network appears as brown lines forming a honeycomb grid in dermoscopy images of melanocytic lesions."] * 6)
    b = " ".join(["Gradient boosting trees tune learning rate and depth to minimise validation loss on tabular benchmarks."] * 6)
    ch = semantic_chunk_text(f"## Topic mix\n\n{a} {b}", HashingEmbedder(), min_words=30, max_words=150)
    assert len(ch) >= 2 and all(c["heading"] == "Topic mix" for c in ch)
    assert not any("pigment" in c["text"] and "boosting" in c["text"] for c in ch), "a chunk straddles two unrelated topics"


def test_store_semantic_mode_is_recorded_and_deduplicates(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "i"), HashingEmbedder()
    doc = "## A\n\n" + " ".join(["Dermoscopy magnifies the skin surface for examination of pigment structures."] * 12) + "\n\n## B\n\n" + " ".join(["Convolutional networks learn visual features from labelled images during training."] * 12)
    n = kb.add_document(doc, {"id": "x", "doi": "10.1/x", "year": "2020"}, emb, semantic=True)
    assert n >= 2 and kb.manifest["chunking"] == "structure+semantic" and all(c.get("doi") == "10.1/x" for c in kb.chunks)
    assert kb.add_document(doc, {"id": "y"}, emb, semantic=True) == 0


def test_ingest_script_reports_failures_honestly_and_ingests_local(tmp_path):
    kb = tmp_path / "kb"; (kb / "local").mkdir(parents=True)
    (kb / "sources.yaml").write_text("sources:\n  - {id: dead, title: Dead, publisher: P, url: 'http://127.0.0.1:9/none', type: html}\n", encoding="utf-8")
    (kb / "local" / "n.txt").write_text("## T\n\n" + " ".join(["Dermoscopy is an imaging technique for pigmented skin lesions used in clinics."] * 10), encoding="utf-8")
    (kb / "local" / "n.meta.json").write_text(json.dumps({"reviewed_for_ingestion": True, "license": "CC BY 4.0"}), encoding="utf-8")
    env = {**os.environ, "DERMA_KB": str(kb), "PYTHONPATH": str(ROOT), "DERMA_NO_DOTENV": "1"}
    r = subprocess.run([sys.executable, "scripts/rag_ingest.py", "--embedder", "hashing"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=200)
    assert r.returncode == 0, r.stderr[-800:]
    rep = json.loads((kb / "ingest_report.json").read_text(encoding="utf-8"))
    assert rep["sources"]["dead"]["status"] == "fetch_failed" and rep["sources"]["local-n"]["status"] == "ingested" and rep["semantic_chunking"] is True
    assert "Not ingested" in r.stdout
    manifest = json.loads((kb / "index" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["vector_backend"] in {"faiss", "numpy"}
    if manifest["vector_backend"] == "faiss":
        assert (kb / "index" / "faiss.index").is_file()
    else:
        assert not (kb / "index" / "faiss.index").exists()


def test_derivative_license_policy_is_conservative():
    from scripts.rag_ingest import _allows_adaptation_license

    assert _allows_adaptation_license("https://creativecommons.org/licenses/by/4.0/")
    assert _allows_adaptation_license("CC BY 4.0")
    assert _allows_adaptation_license("CC BY-NC-SA 4.0")
    assert _allows_adaptation_license("https://creativecommons.org/licenses/by-nc-sa/4.0/")
    assert _allows_adaptation_license("CC0 1.0")
    assert not _allows_adaptation_license("https://creativecommons.org/licenses/by-nc-nd/4.0/")
    assert not _allows_adaptation_license("CC BY-ND 4.0")
    assert not _allows_adaptation_license("")
    assert not _allows_adaptation_license("Free to read")


def test_aad_source_policy_is_metadata_only():
    from scripts.rag_ingest import _source_ingest_policy

    assert _source_ingest_policy({"ingest_policy": "metadata_only"}) == "metadata_only"
    assert _source_ingest_policy({}) == "require_explicit_adaptation_license"


def test_no_derivatives_articles_are_rejected():
    import importlib.util
    from pathlib import Path
    from src.rag.acquire import parse_jats
    spec = importlib.util.spec_from_file_location("ingest_cli", Path(__file__).resolve().parents[1] / "scripts" / "rag_ingest.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

    def accepted(inner):
        xml = ('<pmc-articleset><article xmlns:ali="http://www.niso.org/schemas/ali/1.0/"><front><article-meta>'
               '<article-id pub-id-type="pmcid">PMC1</article-id><title-group><article-title>T</article-title></title-group>'
               f'<permissions><license>{inner}</license></permissions></article-meta></front><body><p>{"word " * 150}</p></body></article></pmc-articleset>')
        return m._allows_adaptation_license(parse_jats(xml)[0]["license"])

    assert not accepted("<license-p>Creative Commons Attribution-NonCommercial-NoDerivs License.</license-p>")
    assert not accepted("<license-p>Creative Commons Attribution terms. " + "x " * 100 + "No derivative works permitted.</license-p>")
    assert accepted("<ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref><license-p>Open access.</license-p>")
