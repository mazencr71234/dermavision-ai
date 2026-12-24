"""Extraction, cleaning and chunking of source documents."""
from __future__ import annotations
import hashlib
import re
from pathlib import Path

BOILER = re.compile(r"^(skip to (main )?content|share|print|cite|download pdf|cookie|accept (all )?cookies|menu|search|log ?in|sign ?in|subscribe|advertisement|back to top)\b", re.I)


def html_metadata(html: str) -> dict:
    """Extract conservative citation metadata from HTML without guessing licenses."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    def meta_value(*names: str) -> str:
        for name in names:
            tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
            if tag and tag.get("content"):
                return str(tag["content"]).strip()
        return ""
    license_link = soup.find("link", rel=lambda value: value and "license" in ([v.lower() for v in value] if isinstance(value, list) else str(value).lower().split()))
    license_value = (license_link.get("href", "") if license_link else "") or meta_value("dc.rights", "dc.rights.uri", "license", "rights")
    canonical = soup.find("link", rel="canonical")
    return {
        "page_title": (soup.title.get_text(" ", strip=True) if soup.title else ""),
        "author": meta_value("author", "citation_author", "dc.creator"),
        "published": meta_value("article:published_time", "citation_publication_date", "datePublished", "dc.date"),
        "license": license_value[:500],
        "canonical_url": canonical.get("href", "") if canonical else "",
    }


def extract_html(html: str) -> tuple[str, str]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "")
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg", "button", "iframe"]):
        t.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    parts = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "blockquote"]):
        tx = el.get_text(" ", strip=True)
        if tx:
            parts.append(("## " + tx) if el.name in {"h1", "h2", "h3", "h4"} else tx)
    return title, "\n\n".join(parts)


def extract_pdf(path: Path) -> tuple[str, str]:
    import pymupdf
    with pymupdf.open(path) as d:
        return (d.metadata or {}).get("title", "") or "", "\n\n".join(p.get_text("text") for p in d)


def clean_text(text: str) -> str:
    lines = []
    for ln in text.replace("\r", "").split("\n"):
        ln = re.sub(r"[ \t\u00a0]+", " ", ln).strip()
        if not ln:
            lines.append("")                      # keep paragraph breaks
        elif not (len(ln.split()) < 4 and BOILER.match(ln)):
            lines.append(ln)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return out.strip()


def chunk_text(text: str, max_words: int = 180, overlap_words: int = 30) -> list[dict]:
    """Paragraph-aware chunks that remember the nearest heading. Returns [{text, heading}]."""
    # Markdown/plain-text headings (#..######) are normalised to "## " and isolated on their own paragraph, so a heading that is
    # directly followed by body text (no blank line) no longer swallows that text.
    text = re.sub(r"(?m)^#{1,6}[ \t]+", "## ", text)
    text = re.sub(r"(?m)^(## .*)$", r"\n\1\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    heading, buf, n, chunks, fresh = "", [], 0, [], False   # fresh = buf holds text not yet emitted (not just an overlap tail)

    def flush():
        nonlocal buf, n, fresh
        if buf and fresh:
            chunks.append({"text": " ".join(buf).strip(), "heading": heading})
            tail = " ".join(" ".join(buf).split()[-overlap_words:]) if overlap_words else ""
            buf, n = ([tail] if tail else []), len(tail.split())
        else:
            buf, n = [], 0
        fresh = False

    def add(piece: str):
        nonlocal n, fresh
        buf.append(piece); n += len(piece.split()); fresh = True

    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if para.startswith("## "):
            flush(); buf, n = [], 0; heading = para[3:].strip(); continue
        words = para.split()
        if len(words) > max_words:                      # split very long paragraphs on sentence boundaries
            cur = []
            for sent in re.split(r"(?<=[.!?])\s+", para):
                cur.append(sent)
                if sum(len(x.split()) for x in cur) >= max_words:
                    add(" ".join(cur)); flush(); cur = []
            if cur:
                add(" ".join(cur))
        else:
            add(para)
        if n >= max_words:
            flush()
    flush()
    return [c for c in chunks if len(c["text"].split()) >= 15]


def text_hash(t: str) -> str:
    return hashlib.sha256(re.sub(r"\W+", " ", t.lower()).strip().encode()).hexdigest()
