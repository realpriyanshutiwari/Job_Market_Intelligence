"""Resume upload: turn a PDF / DOCX / TXT file into plain text for skill extraction.

Design choices:
* pypdf for PDFs (pure Python, no system dependencies). Layout-heavy resumes (two columns, tables)
  can come out in a jumbled order — fine for skill extraction, which doesn't depend on order, and the
  app shows the text so the user can fix it.
* DOCX is read straight from its XML (a .docx is a zip file), so no extra dependency is needed.
* Scanned PDFs have no text layer -> we say so clearly instead of returning nothing silently.
  (OCR with Tesseract would fix this but needs a system install; left as an extension.)
* Emails and phone numbers are removed before analysis: they're not needed and we shouldn't process
  more personal data than necessary. Nothing is written to disk.
"""
from __future__ import annotations

import io
import os
import re
import zipfile
from functools import lru_cache

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b|\+\d{1,3}[ .-]?\d[\d .-]{7,}\d")


def _pdf_text(data: bytes) -> str:
    """Page text PLUS the URLs behind clickable words. Resumes often show "GitHub" / "LinkedIn" as links whose URL
    never appears in the text, so plain text extraction would wrongly conclude there are no links."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    urls = []
    for page in reader.pages:
        for annot in page.get("/Annots") or []:
            try:
                uri = annot.get_object().get("/A", {}).get("/URI")
            except Exception:  # noqa: BLE001
                uri = None
            if uri and not str(uri).startswith("mailto:") and str(uri) not in urls:
                urls.append(str(uri))
    return text + ("\nLinks: " + " ".join(urls) if urls else "")


def _docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    return re.sub(r"&amp;", "&", re.sub(r"&lt;", "<", re.sub(r"&gt;", ">", text)))


PROFILE_URL = re.compile(r"(?i)((?:linkedin\.com/in|github\.com|gitlab\.com|kaggle\.com)/)([\w.-]+)")
PLACEHOLDER = re.compile(r"(?i)your[-_]?(profile|username|name|handle)|username|xxxx")


def redact_contacts(text: str) -> str:
    text = PHONE.sub("[phone]", EMAIL.sub("[email]", text))
    return PROFILE_URL.sub(lambda m: m.group(0) if PLACEHOLDER.search(m.group(2)) else m.group(1) + "[handle]", text)


@lru_cache(maxsize=1)
def get_pii_ner():
    """Pre-trained BERT NER (CoNLL-03: PER/ORG/LOC/MISC), used to remove people's names. Required (neural-only)."""
    from jmi.nlp.encoder import ModelUnavailable, _overrides, set_status
    if "pii" in _overrides:
        set_status("name redaction", "stand-in (test)")
        return _overrides["pii"]
    model = os.getenv("PII_NER_MODEL", "dslim/bert-base-NER")
    try:
        from transformers import pipeline
        ner = pipeline("token-classification", model=model, aggregation_strategy="simple")
    except Exception as e:  # noqa: BLE001
        set_status("name redaction", f"MISSING: {type(e).__name__}")
        raise ModelUnavailable(f"Name-recognition model '{model}' could not be loaded ({e}). It downloads "
                               "automatically on first use: check your internet connection.") from e
    set_status("name redaction", f"neural: {model}")
    return ner


PER_MIN_SCORE = float(os.getenv("PII_MIN_SCORE", 0.80))


def redact_names(text: str, ner=None) -> str:
    """Replace PERSON entities with [name] (neural NER). Resume headers often write the name in CAPITALS, which
    cased models are unsure about (seen on a real resume), so the first lines are ALSO read Title-Cased by the same
    model; .title() keeps character offsets, so spans map back exactly."""
    ner = ner if ner is not None else get_pii_ner()
    if not text:
        return text
    found = list(ner(text[:4000]))
    head = text[:300]
    if any(w.isupper() and len(w) > 2 for w in head.split()):
        found += list(ner(head.title()))
    spans = sorted({(e["start"], e["end"]) for e in found
                    if e.get("entity_group") == "PER" and e.get("score", 0) >= PER_MIN_SCORE and e["end"] - e["start"] >= 3})
    merged: list[list[int]] = []
    for st, en in spans:
        # Name ke adjacent letters bhi expand karte hain, taaki half-cut naam system se bypass na kare.
        while st > 0 and text[st - 1].isalnum():
            st -= 1
        while en < len(text) and text[en].isalnum():
            en += 1
        if merged and st <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], en)
        else:
            merged.append([st, en])
    out, last = [], 0
    for st, en in merged:
        out += [text[last:st], "[name]"]
        last = en
    return "".join(out) + text[last:]


def extract_resume_text(data: bytes, filename: str) -> tuple[str, str | None]:
    """Returns (text, warning_or_None)."""
    name = filename.lower()
    try:
        if name.endswith(".pdf"):
            text = _pdf_text(data)
        elif name.endswith(".docx"):
            text = _docx_text(data)
        else:
            text = data.decode("utf-8", errors="ignore")
    except Exception as e:  # noqa: BLE001
        return "", f"Couldn't read {filename}: {e}. Paste the text instead."
    from jmi.cleaning.text_rules import normalize_resume_text
    text = normalize_resume_text(text)
    if len(text) < 50:
        return text, ("Almost no text found. If this is a scanned PDF (an image), it has no text layer — "
                      "export it as a text-based PDF or paste the text.")
    return redact_names(redact_contacts(text)), None
