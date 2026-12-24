"""RAG tests use a TINY TEST-ONLY corpus written for the tests; it is not part of the shipped knowledge base."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from src.rag.assistant import RagAssistant, is_arabic
from src.rag.embeddings import HashingEmbedder
from src.rag.processing import chunk_text, clean_text, extract_html
from src.rag.store import KnowledgeBase

DOC_A = "\n\n".join(["## Dermoscopy basics", "Dermoscopy is a non-invasive imaging technique that magnifies skin structures below the surface. " * 3,
                     "## Pigment network", "A pigment network appears as a grid of brownish lines in many melanocytic lesions seen under dermoscopy. " * 3])
DOC_B = "\n\n".join(["## Segmentation", "Image segmentation separates the lesion region from the surrounding skin using masks and boundaries. " * 4])


def build(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "idx"), HashingEmbedder()
    kb.add_document(DOC_A, {"id": "a", "title": "Doc A", "publisher": "TestPub", "url": "http://x/a"}, emb)
    kb.add_document(DOC_B, {"id": "b", "title": "Doc B", "publisher": "TestPub", "url": "http://x/b"}, emb)
    kb.save(); return kb


class FakeLLM:
    def __init__(self, text): self.text, self.calls = text, []
    @property
    def messages(self): return self
    def create(self, **kw):
        self.calls.append(kw); return NS(content=[NS(type="text", text=self.text)])


def test_html_extraction_and_cleaning():
    t, txt = extract_html("<html><title>T</title><nav>menu</nav><main><h2>Head</h2><p>Body text here for testing purposes.</p></main><footer>foot</footer></html>")
    assert t == "T" and "menu" not in txt and "foot" not in txt and "## Head" in txt
    assert clean_text("Skip to content\n\nreal paragraph text with many words in it") .startswith("real")


def test_chunking_keeps_heading_and_size():
    ch = chunk_text(DOC_A, max_words=40, overlap_words=5)
    assert ch and all(c["heading"] for c in ch) and max(len(c["text"].split()) for c in ch) < 120


def test_markdown_heading_directly_followed_by_text_is_not_lost():
    md = "# Title line\nThis body sentence directly follows its heading and contains enough words to become a chunk of its own here.\n### Sub heading\nAnother body sentence that also follows a heading without any blank line and has plenty of words in it too."
    ch = chunk_text(md, max_words=60, overlap_words=0)
    assert len(ch) == 2 and ch[0]["heading"] == "Title line" and "directly follows" in ch[0]["text"] and ch[1]["heading"] == "Sub heading"


def test_dedup_and_update(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "i"), HashingEmbedder()
    n1 = kb.add_document(DOC_A, {"id": "a"}, emb)
    assert n1 > 0 and kb.add_document(DOC_A, {"id": "a"}, emb) == n1          # re-ingest replaces, no growth
    assert len(kb.chunks) == n1
    assert kb.add_document(DOC_A, {"id": "a-copy"}, emb) == 0                  # identical content is not stored twice


def test_no_index(tmp_path):
    r = RagAssistant(tmp_path / "none").ask("what is dermoscopy?")
    assert r["mode"] == "no_index" and r["citations"] == []


def test_extractive_without_llm(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False); build(tmp_path)
    r = RagAssistant(tmp_path / "idx").ask("What is a pigment network in dermoscopy?")
    assert r["mode"] == "extractive" and r["citations"][0]["url"].startswith("http://x/") and "pigment" in r["citations"][0]["snippet"].lower()


def test_insufficient_does_not_call_llm(tmp_path):
    build(tmp_path); llm = FakeLLM("should not be used")
    r = RagAssistant(tmp_path / "idx", llm_client=llm).ask("Who won the football world cup?")
    assert r["mode"] == "insufficient" and not llm.calls


def test_llm_citations_are_verified(tmp_path):
    build(tmp_path); llm = FakeLLM("A pigment network is a grid of brownish lines [S1]. Another claim [S9].")
    r = RagAssistant(tmp_path / "idx", llm_client=llm).ask("What is a pigment network?", model_output={"label": "nv"})
    assert r["mode"] == "llm" and "[S9]" not in r["answer"] and [c["id"] for c in r["citations"]] == ["S1"]
    sent = llm.calls[-1]
    assert "NOT medical fact" in sent["messages"][-1]["content"] and "diagnosis" in sent["system"]


def test_arabic_detection_and_query_translation(tmp_path):
    assert is_arabic("ما هو الديرموسكوبي؟") and not is_arabic("what is it")
    build(tmp_path); llm = FakeLLM("pigment network in dermoscopy")     # used for translation, then for the answer
    r = RagAssistant(tmp_path / "idx", llm_client=llm).ask("ما هي شبكة الصبغة؟")
    assert r["lang"] == "ar" and r["mode"] in {"llm", "insufficient"} and len(llm.calls) >= 1


def test_last_short_section_is_kept_and_overlap_tail_is_not_emitted_alone():
    text = "## One\n\n" + " ".join(["alpha"] * 40) + ".\n\n## Two\n\n" + " ".join(["beta"] * 30) + "."
    ch = chunk_text(text, max_words=180, overlap_words=30)
    assert [c["heading"] for c in ch] == ["One", "Two"] and all("alpha" not in c["text"] for c in ch[1:])


def test_semantic_chunking_keeps_single_short_and_two_sentence_sections():
    from src.rag.semantic import semantic_chunk_text
    emb = HashingEmbedder()
    cases = [
        "## Tiny\n\nOne short sentence.",
        "## Tiny\n\nOne short sentence. A second short sentence.",
        "A paragraph without a heading and only a few words.",
    ]
    for text in cases:
        chunks = semantic_chunk_text(text, emb)
        assert chunks
        source_words = len(" ".join(line for line in text.splitlines() if not line.startswith("#")).split())
        output_words = sum(len(item["text"].split()) for item in chunks)
        assert output_words == source_words


def test_semantic_short_tail_merge_regression_does_not_raise():
    from src.rag.semantic import semantic_split

    class FixedEmbedder:
        # First three sentences are one topic; the final sentence is orthogonal.
        def encode(self, texts):
            vectors = [[1.0, 0.0]] * (len(texts) - 1) + [[0.0, 1.0]]
            return np.asarray(vectors, dtype=np.float32)

    sentences = [" ".join([f"topic{i}"] * 10) for i in range(3)] + ["tail words"]
    chunks = semantic_split(sentences, FixedEmbedder(), min_words=10, max_words=100, window=2)
    assert len(chunks) == 1
    assert "tail words" in chunks[0]
    assert sum(len(chunk.split()) for chunk in chunks) == sum(len(sentence.split()) for sentence in sentences)


def test_store_persists_backend_and_uses_available_search_path(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "idx"), HashingEmbedder()
    kb.add_document(DOC_A, {"id": "a", "title": "Doc A"}, emb)
    kb.add_document(DOC_B, {"id": "b", "title": "Doc B"}, emb)
    kb.save()
    loaded = KnowledgeBase(tmp_path / "idx").load()
    assert loaded.backend in {"faiss", "numpy"}
    assert loaded.manifest["vector_backend"] == loaded.backend
    hits = loaded.search(emb.encode(["pigment network brown lines"])[0], 2)
    assert hits and "pigment" in hits[0]["text"].lower()
    assert all("source_id" in item and "chunk_id" in item for item in hits)


def test_store_numpy_fallback_when_faiss_is_unavailable(tmp_path, monkeypatch):
    import src.rag.store as store_module
    monkeypatch.setattr(store_module, "faiss", None)
    kb, emb = store_module.KnowledgeBase(tmp_path / "idx"), HashingEmbedder()
    kb.add_document(DOC_A, {"id": "a"}, emb)
    kb.save()
    assert kb.backend == "numpy"
    assert not (tmp_path / "idx" / "faiss.index").exists()
    loaded = store_module.KnowledgeBase(tmp_path / "idx").load()
    assert loaded.backend == "numpy"
    assert loaded.load_warnings
    assert loaded.search(emb.encode(["dermoscopy imaging"])[0], 1)


def test_store_rejects_query_dimension_mismatch(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "idx"), HashingEmbedder()
    kb.add_document(DOC_A, {"id": "a"}, emb)
    with pytest.raises(ValueError, match="dimension mismatch"):
        kb.search(np.zeros(16, dtype=np.float32), 3)


def test_assistant_reports_corrupt_index(tmp_path):
    idx = tmp_path / "idx"
    idx.mkdir()
    (idx / "chunks.jsonl").write_text("{}\n", encoding="utf-8")
    np.save(idx / "embeddings.npy", np.zeros((1, 8), dtype=np.float32))
    (idx / "manifest.json").write_text('{"embedder":"hashing-lexical","dim":8}', encoding="utf-8")
    status = RagAssistant(idx).status()
    assert status["index_built"] is True and status["reason"] == "index_error"
    answer = RagAssistant(idx).ask("What is dermoscopy?")
    assert answer["mode"] == "index_error"


def test_store_uses_faiss_search_and_persists_index_when_faiss_available(tmp_path, monkeypatch):
    import pickle
    import src.rag.store as store_module

    class FakeIndex:
        def __init__(self, dim):
            self.d = int(dim)
            self.vectors = np.zeros((0, self.d), dtype=np.float32)

        @property
        def ntotal(self):
            return len(self.vectors)

        def add(self, vectors):
            self.vectors = np.vstack([self.vectors, np.asarray(vectors, dtype=np.float32)])

        def search(self, query, k):
            scores = self.vectors @ np.asarray(query, dtype=np.float32)[0]
            ix = np.argsort(-scores)[:k]
            return scores[ix][None, :], ix.astype(np.int64)[None, :]

    class FakeFaiss:
        IndexFlatIP = FakeIndex

        @staticmethod
        def write_index(index, filename):
            with open(filename, "wb") as f:
                pickle.dump((index.d, index.vectors), f)

        @staticmethod
        def read_index(filename):
            with open(filename, "rb") as f:
                dim, vectors = pickle.load(f)
            index = FakeIndex(dim)
            index.add(vectors)
            return index

    monkeypatch.setattr(store_module, "faiss", FakeFaiss)
    kb, emb = store_module.KnowledgeBase(tmp_path / "idx"), HashingEmbedder()
    kb.add_document(DOC_A, {"id": "a", "title": "Doc A"}, emb)
    kb.add_document(DOC_B, {"id": "b", "title": "Doc B"}, emb)
    kb.save()
    assert kb.backend == "faiss"
    assert (tmp_path / "idx" / "faiss.index").is_file()

    loaded = store_module.KnowledgeBase(tmp_path / "idx").load()
    assert loaded.backend == "faiss"
    hits = loaded.search(emb.encode(["pigment network brown lines"])[0], 2)
    assert hits and "pigment" in hits[0]["text"].lower()


def test_status_reports_embedding_model_unavailable_without_claiming_rag_ready(tmp_path, monkeypatch):
    import src.rag.assistant as assistant_module

    build(tmp_path)
    def unavailable(*args, **kwargs):
        raise RuntimeError("model files are not cached locally")
    monkeypatch.setattr(assistant_module, "get_embedder", unavailable)
    status = assistant_module.RagAssistant(tmp_path / "idx").status()
    assert status["index_built"] is True
    assert status["available"] is False
    assert status["reason"] == "embedding_unavailable"


def test_failed_document_reingest_does_not_remove_existing_source_chunks(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "idx"), HashingEmbedder()
    kb.add_document(DOC_A, {"id": "a"}, emb)
    before_chunks = [dict(item) for item in kb.chunks]
    before_emb = kb.emb.copy()

    class FailingEmbedder:
        name = emb.name
        multilingual = emb.multilingual
        min_score = emb.min_score

        def encode(self, texts):
            raise RuntimeError("embedding backend unavailable")

    with pytest.raises(RuntimeError, match="embedding backend unavailable"):
        kb.add_document(DOC_B, {"id": "a"}, FailingEmbedder())

    assert kb.chunks == before_chunks
    assert np.array_equal(kb.emb, before_emb)
