"""Grounded RAG assistant: retrieve -> optionally generate -> source-checked citations.

Modes returned to the UI:
  no_index            no knowledge base has been built
  index_error         index files are incomplete/corrupt
  embedding_unavailable the exact embedder used by the index is unavailable
  insufficient        retrieval did not find sufficiently relevant evidence
  llm                 answer generated from retrieved passages with valid source ids
  extractive          retrieved source passages are returned without an LLM
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from config.settings import DISCLAIMER_AR, DISCLAIMER_EN, KB
from src.rag.embeddings import get_embedder
from src.rag.store import KnowledgeBase

log = logging.getLogger(__name__)
ARABIC = re.compile(r"[\u0600-\u06FF]")
CITATION_RE = re.compile(r"\[(S\d+)\]")

SYSTEM = """You are the DermaVision AI knowledge assistant for a RESEARCH AND EDUCATIONAL prototype about dermoscopy and skin lesions.
Rules (strict):
1. Answer ONLY from the numbered SOURCES provided. Cite every factual sentence with [S1], [S2]... using only those numbers. Never invent sources, studies, numbers or URLs.
2. If the sources do not contain enough information, say so plainly and do not fill the gap from your own knowledge.
3. Never give a diagnosis, a treatment plan or a prescription. Never say a lesion is or is not cancer. Encourage seeing a dermatologist for any concern.
4. If MODEL OUTPUT is provided, treat it only as a machine prediction of a research model, not medical fact; its confidence is not a clinical probability. Keep it clearly separate from the retrieved medical information.
5. Answer in the language of the user's question (Arabic or English). Keep technical terms in English in parentheses when answering in Arabic. Be concise and clear.
6. Do not cite a source unless the supplied passage supports the sentence. If the passages do not answer the question, say that evidence is insufficient."""


# Curated Arabic clinical-concept framing for common dermoscopy topics (used ONLY to frame
# retrieved English source evidence naturally in Arabic — never fabricates facts).
_CLASS_LABELS_AR = {
    "akiec": "التقرن السفعي / السرطان داخل الظهارة (AKIEC)",
    "bcc": "سرطان الخلايا القاعدية (BCC)",
    "bkl": "الآفات الشبيهة بالتقرن الحميد (BKL)",
    "df": "الورم الليفي الجلدي (DF)",
    "mel": "الميلانوما (MEL)",
    "nv": "الشامة الميلانينية (NV)",
    "vasc": "الآفة الوعائية (VASC)",
}
_CLASS_LABELS_EN = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma (AKIEC)",
    "bcc": "Basal cell carcinoma (BCC)",
    "bkl": "Benign keratosis-like lesions (BKL)",
    "df": "Dermatofibroma (DF)",
    "mel": "Melanoma (MEL)",
    "nv": "Melanocytic nevus (NV)",
    "vasc": "Vascular lesion (VASC)",
}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])")
_TOKEN_RE = re.compile(r"[A-Za-z\u0600-\u06FF]{3,}")
_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "what", "when", "where", "which", "who", "how", "why", "does", "can",
    "will", "about", "into", "their", "there", "these", "those", "been", "being", "than", "then",
    "also", "more", "most", "some", "such", "only", "over", "after", "before", "between", "both",
    "through", "during", "without", "within", "along", "across", "may", "might", "should", "would",
    "could", "they", "them", "its", "our", "your", "you", "one", "two", "all", "any", "each",
}
_BOILERPLATE = (
    "click here", "subscribe", "cookie", "copyright", "all rights reserved",
    "read more", "learn more", "back to top", "figure ", "table ", "et al.",
    "doi:", "http://", "https://", "www.", "issn", "pmid", "pmcid",
)


_AR_EN_QUERY_TERMS = (
    ("الديرموسكوبي", "dermoscopy dermoscopic"),
    ("ديرموسكوب", "dermoscopy dermoscopic"),
    ("ديرموسكوبي", "dermoscopy dermoscopic"),
    ("المنظار الجلدي", "dermoscopy dermoscopic"),
    ("الميلانوما", "melanoma"),
    ("ميلانوما", "melanoma"),
    ("الشامة", "melanocytic nevus nevi mole"),
    ("الشامات", "melanocytic nevi moles"),
    ("الورم الميلانيني", "melanoma"),
    ("خلايا قاعدية", "basal cell carcinoma bcc"),
    ("الخلايا القاعدية", "basal cell carcinoma bcc"),
    ("التقرن السفعي", "actinic keratosis akiec"),
    ("التقرن الحميد", "benign keratosis bkl"),
    ("الورم الليفي الجلدي", "dermatofibroma df"),
    ("الآفات الوعائية", "vascular lesion vasc"),
    ("آفة وعائية", "vascular lesion vasc"),
    ("آفات جلدية", "skin lesion"),
    ("آفة جلدية", "skin lesion"),
    ("معايير", "criteria"),
    ("التقسيم", "segmentation"),
    ("التصنيف", "classification"),
    ("الحدود", "border boundary"),
    ("اللون", "color pigmentation"),
    ("التماثل", "asymmetry"),
    ("سرطان الجلد", "skin cancer"),
    ("خزعة", "biopsy histopathology"),
    ("ثقة النموذج", "model confidence score probability"),
)


def _expand_arabic_query(q: str) -> str:
    extra = []
    for ar_term, en_term in _AR_EN_QUERY_TERMS:
        if ar_term in q:
            extra.append(en_term)
    # Also keep any ASCII/Latin medical terms already in the query (e.g. ABCDE, BCC, MEL)
    if not extra:
        return q
    return f"{q} {' '.join(dict.fromkeys(extra))}"


def _clean_sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    s = re.sub(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]", "", s)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    return s.strip(" \t\n•*-–—|")


def _extract_grounded_sentences(hits: list[dict], question: str, max_sentences: int = 4) -> list[tuple[str, str]]:
    """Select concise, high-relevance, non-redundant sentences from retrieved passages.

    Returns list of (source_key, cleaned_sentence). Never fabricates content.
    """
    q_tokens = {w.lower() for w in _TOKEN_RE.findall(question) if w.lower() not in _STOP}
    candidates: list[tuple[float, str, str, set[str]]] = []

    for idx, hit in enumerate(hits):
        key = f"S{idx + 1}"
        chunk_score = float(hit.get("score", 0.0))
        raw_text = str(hit.get("text", "") or "").replace("\n", " ")
        # Skip heading-only lines and overly noisy reference blocks
        sents = _SENT_SPLIT.split(raw_text)
        for pos, raw in enumerate(sents[:18]):
            sent = _clean_sentence(raw)
            if len(sent) < 42 or len(sent) > 340:
                continue
            low = sent.lower()
            if any(b in low for b in _BOILERPLATE):
                continue
            # Require mostly readable prose
            alpha_ratio = sum(ch.isalpha() for ch in sent) / max(len(sent), 1)
            if alpha_ratio < 0.65:
                continue
            s_tokens = {w.lower() for w in _TOKEN_RE.findall(sent) if w.lower() not in _STOP}
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
            pos_bonus = 0.08 if pos < 3 else 0.0
            score = chunk_score * 0.72 + overlap * 0.55 + pos_bonus
            candidates.append((score, key, sent, s_tokens))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[str, str]] = []
    chosen_tokens: list[set[str]] = []

    for _, key, sent, toks in candidates:
        # Deduplicate near-identical sentences (Jaccard similarity >= 0.55)
        if any(len(toks & prev) / max(len(toks | prev), 1) >= 0.55 for prev in chosen_tokens):
            continue
        chosen.append((key, sent))
        chosen_tokens.append(toks)
        if len(chosen) >= max_sentences:
            break
    return chosen


def _format_model_context(model_output: dict | None, lang: str) -> str:
    if not model_output:
        return ""
    parts = []
    for k, display in (("efficientnet", "EfficientNetB0"), ("svm", "SVM")):
        info = model_output.get(k)
        if not info or not info.get("label"):
            continue
        lbl = str(info["label"]).lower()
        conf = info.get("confidence", 0)
        if lang == "ar":
            name = _CLASS_LABELS_AR.get(lbl, lbl.upper())
            parts.append(f"{display}: {name} (درجة النموذج {conf:.0%})")
        else:
            name = _CLASS_LABELS_EN.get(lbl, lbl.upper())
            parts.append(f"{display}: {name} (model score {conf:.0%})")
    if not parts:
        return ""
    if lang == "ar":
        return "سياق التحليل الحالي (مخرجات بحثية وليست تشخيصاً طبياً): " + " · ".join(parts) + "."
    return "Current analysis context (research-model outputs, not a diagnosis): " + " · ".join(parts) + "."


def _synthesize_grounded(question: str, hits: list[dict], lang: str, model_output: dict | None) -> tuple[str, set[str]]:
    """Build a concise, evidence-grounded answer directly from retrieved passages (no LLM required)."""
    selected = _extract_grounded_sentences(hits, question, max_sentences=4)
    if not selected:
        return "", set()

    used = {k for k, _ in selected}
    ctx_note = _format_model_context(model_output, lang)
    body = " ".join(f"{sent} [{key}]" for key, sent in selected)

    if lang == "ar":
        # Natural concise Arabic framing with grounded peer-reviewed evidence
        # (never pretends to be a generative LLM or invents medical claims)
        lines = [
            "استناداً إلى المصادر الطبية المفهرسة الأكثر صلة بسؤالك، توضح الأدلة المتاحة النقاط التالية:",
            "",
            body,
        ]
        if ctx_note:
            lines.extend(["", ctx_note])
        lines.extend([
            "",
            "هذا الملخص مستند إلى الأدلة العلمية المسترجعة لأغراض البحث والتثقيف فقط، ولا يُعد تشخيصاً طبياً.",
        ])
        return "\n".join(lines), used

    lines = [body]
    if ctx_note:
        lines.extend(["", ctx_note])
    lines.extend([
        "",
        "For any clinical concern, consult a dermatologist; this summary is for research and educational use only.",
    ])
    return "\n".join(lines), used


class RagAssistant:
    def __init__(self, kb_dir: Path = KB / "index", llm_client=None, model: str | None = None, top_k: int = 5):
        self.kb_dir, self.top_k = Path(kb_dir), int(top_k)
        self.model = model or os.getenv("LLM_MODEL", "claude-sonnet-4-6")
        self._client, self._kb, self._emb = llm_client, None, None
        self._load_error: str | None = None
        self._embed_error: str | None = None

    @staticmethod
    def _llm_configured(client=None) -> bool:
        return bool(client or os.getenv("ANTHROPIC_API_KEY"))

    def status(self) -> dict:
        kb = KnowledgeBase(self.kb_dir)
        info = {
            "available": False,
            "index_built": kb.exists,
            "llm_configured": self._llm_configured(self._client),
            "retrieval_backend": "unavailable",
            "warnings": [],
        }
        if not kb.exists:
            info["reason"] = "no_index"
            return info
        try:
            kb.load()
            embedder_name = kb.manifest.get("embedder")
            info.update(
                n_chunks=len(kb.chunks),
                n_sources=len({c.get("source_id") for c in kb.chunks}),
                embedder=embedder_name,
                multilingual=kb.manifest.get("multilingual", False),
                updated_at=kb.manifest.get("updated_at"),
                retrieval_backend=kb.backend,
                warnings=kb.load_warnings,
            )
            if not kb.chunks:
                info["reason"] = "empty_index"
                return info
            # Status checks only local availability; GET /api/status must not
            # trigger a network download of a sentence-transformer model.
            try:
                self._emb = get_embedder(embedder_name, allow_fallback=False, local_files_only=True)
            except Exception as exc:
                info["reason"] = "embedding_unavailable"
                info["detail"] = f"{type(exc).__name__}: {str(exc)[:240]}"
                info["warnings"] = [*kb.load_warnings, info["detail"]]
                return info
            info["available"] = True
            info["assistant_mode"] = "llm" if info["llm_configured"] else "grounded"
        except Exception as exc:
            info["reason"] = "index_error"
            info["detail"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            info["warnings"] = [info["detail"]]
        return info

    def _load(self):
        if self._kb is not None:
            return self._kb
        if self._load_error:
            return None
        kb = KnowledgeBase(self.kb_dir)
        if not kb.exists:
            return None
        try:
            kb.load()
            embedder_name = kb.manifest.get("embedder")
            if not embedder_name:
                raise ValueError("index manifest does not declare its embedder")
            # Never silently switch a semantic index to lexical hashing (or vice versa).
            self._emb = get_embedder(embedder_name, allow_fallback=False)
            self._kb = kb
            return self._kb
        except Exception as exc:
            message = f"{type(exc).__name__}: {str(exc)[:240]}"
            if "embedding model unavailable" in str(exc).lower() or "sentence-transformers" in str(exc).lower():
                self._embed_error = message
            else:
                self._load_error = message
            log.warning("RAG load failed: %s", message)
            return None

    def _llm(self):
        if self._client:
            return self._client
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                self._client = anthropic.Anthropic()
                return self._client
            except Exception as exc:
                log.warning("Anthropic SDK unavailable: %s", exc)
        return None

    def _translate_query(self, q: str, llm) -> str:
        if llm is None:
            return q
        try:
            response = llm.messages.create(
                model=self.model,
                max_tokens=120,
                messages=[{"role": "user", "content": "Translate this search query to English. Reply with the translation only:\n" + q}],
            )
            return response.content[0].text.strip() or q
        except Exception as exc:
            log.warning("query translation failed: %s", exc)
            return q

    @staticmethod
    def _cites(srcs: dict, used: set, full: bool = False) -> list[dict]:
        citations = []
        for key, hit in srcs.items():
            if key not in used:
                continue
            citations.append({
                "id": key,
                "title": hit.get("title", ""),
                "publisher": hit.get("publisher", ""),
                "url": hit.get("url", ""),
                "heading": hit.get("heading", ""),
                "score": round(float(hit.get("score", 0.0)), 3),
                **{field: hit[field] for field in ("doi", "year", "journal", "authors", "license") if hit.get(field)},
                "snippet": hit.get("text", "") if full else hit.get("text", "")[:320] + ("…" if len(hit.get("text", "")) > 320 else ""),
            })
        return citations

    def ask(self, question: str, history: list[dict] | None = None, lang: str | None = None, model_output: dict | None = None) -> dict:
        question = (question or "").strip()
        lang = lang or ("ar" if is_arabic(question) else "en")
        disc = DISCLAIMER_AR if lang == "ar" else DISCLAIMER_EN
        base = {"lang": lang, "disclaimer": disc, "citations": []}
        if not question:
            return {**base, "mode": "insufficient", "answer": ""}

        kb = self._load()
        if kb is None:
            if self._embed_error:
                return {**base, "mode": "embedding_unavailable", "answer": "", "detail": self._embed_error}
            if self._load_error:
                return {**base, "mode": "index_error", "answer": "", "detail": self._load_error}
            return {**base, "mode": "no_index", "answer": ""}

        llm = self._llm()
        query = question
        if is_arabic(question) and self._kb.manifest.get("multilingual"):
            query = _expand_arabic_query(question)
        elif is_arabic(question) and not self._kb.manifest.get("multilingual"):
            if llm:
                query = self._translate_query(question, llm)
            else:
                return {**base, "mode": "insufficient", "answer": "",
                        "reason": "arabic_to_english_retrieval_unavailable",
                        "detail": "The current index uses lexical embeddings and no query-translation service is configured."}

        if history:
            previous = " ".join(h.get("content", "") for h in history[-4:] if h.get("role") == "user")[-300:]
            if len(query.split()) < 6 and previous:
                query = f"{previous} {query}".strip()
        try:
            query_vector = self._emb.encode([query])[0]
            hits = [h for h in kb.search(query_vector, self.top_k)
                    if float(h.get("score", 0.0)) >= float(self._kb.manifest.get("min_score", 0.1))]
        except Exception as exc:
            log.exception("RAG retrieval failed")
            return {**base, "mode": "retrieval_error", "answer": "", "detail": f"{type(exc).__name__}: {str(exc)[:240]}"}
        if not hits:
            return {**base, "mode": "insufficient", "answer": ""}

        srcs = {f"S{i + 1}": hit for i, hit in enumerate(hits)}
        if llm is None:
            answer, used = _synthesize_grounded(question, hits, lang, model_output)
            if not answer:
                return {**base, "mode": "insufficient", "answer": ""}
            return {**base, "mode": "grounded", "answer": answer, "citations": self._cites(srcs, used, full=False)}

        context = "\n\n".join(
            f"[{key}] ({hit.get('publisher', '')} – {hit.get('title', '')}"
            f"{' – ' + hit.get('heading', '') if hit.get('heading') else ''})\n{hit.get('text', '')}"
            for key, hit in srcs.items()
        )
        user_content = f"SOURCES:\n{context}\n\n"
        if model_output:
            user_content += f"MODEL OUTPUT (research model prediction, NOT medical fact): {model_output}\n\n"
        user_content += f"QUESTION: {question}"
        messages = [
            {"role": item["role"], "content": item["content"]}
            for item in (history or [])[-6:]
            if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str)
        ] + [{"role": "user", "content": user_content}]
        try:
            response = llm.messages.create(model=self.model, max_tokens=900, system=SYSTEM, messages=messages)
            answer = "".join(block.text for block in response.content if getattr(block, "type", "text") == "text").strip()
        except Exception as exc:
            log.error("LLM call failed: %s", exc)
            answer, used = _synthesize_grounded(question, hits, lang, model_output)
            if not answer:
                return {**base, "mode": "insufficient", "answer": ""}
            return {**base, "mode": "grounded", "answer": answer, "citations": self._cites(srcs, used, full=False)}

        used = set(CITATION_RE.findall(answer))
        invalid = used - set(srcs)
        for bad in invalid:
            answer = answer.replace(f"[{bad}]", "")
        used -= invalid
        return {**base, "mode": "llm", "answer": answer, "citations": self._cites(srcs, used), "uncited": not bool(used)}


def is_arabic(text: str) -> bool:
    text = text or ""
    return len(ARABIC.findall(text)) > len(text) * 0.25
