"""Python mirrors of the SQL cleaning rules (sql/03_core_tables.sql), used by the audit, which reads the CSVs
before anything is in the database. tests/test_database.py checks that both versions agree on examples.

Every rule here comes from inspecting real rows of the Kaggle files:
* job_summary.csv: every summary ends with the scraped buttons "Show more\\r\\nShow less"; \\r\\n line breaks;
  narrow/non-breaking spaces; recruiter e-mails/phones in ~6-9% of summaries; ~1 in 10 summaries is an exact
  copy of another (chains post one template for many stores); ~1 in 3 mention pay ("$16.25 - $16.50 / hour").
* job_skills.csv: some rows hold an error message from the extraction model instead of skills
  ("I'm unable to extract the requested data from the provided context because ...").
* linkedin_job_postings.csv: dates are ISO (2024-01-15) in the original, but M/D/YYYY once re-saved by Excel.
"""
from __future__ import annotations

import re

SHOW_MORE = re.compile(r"\s*Show more\s*Show less\s*$")
ODD_SPACES = re.compile("[    ​﻿]")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE = re.compile(r"\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b|\+\d{1,3}[ .-]?\d[\d .-]{7,}\d")
SALARY = re.compile(r"(?:[$£€]\s?\d[\d,]*(?:\.\d+)?\s?[kK]?)")
SKILLS_JUNK = re.compile(
    r"(unable to (extract|identify|determine|provide)|provided (context|text|job description)"
    r"|does not (contain|include|mention) (any|the|specific)|as an ai|i('| a)m sorry|cannot (extract|identify)"
    r"|no (specific |technical )?skills (were |are )?(found|mentioned|listed))", re.IGNORECASE)
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
US_DATE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}")


def clean_summary(text: str) -> str:
    t = SHOW_MORE.sub("", text or "")
    t = ODD_SPACES.sub(" ", t)
    t = EMAIL.sub("[email]", t)
    t = PHONE.sub("[phone]", t)
    return re.sub(r"\s+", " ", t).strip()


COMPOUND_TAILS = {"makers", "maker", "making", "based", "driven", "level", "time", "scale", "facing", "oriented",
                  "related", "friendly", "specific", "wide", "term", "end", "source", "up", "on", "off", "to", "in"}
BULLETS = "•●▪◦‣–-*"


def normalize_resume_text(text: str) -> str:
    """Tidy PDF/DOCX resume text WITHOUT destroying its structure (found on a real resume: flattening everything
    into one line hid every heading, so 'Projects' was reported missing and contact lines became 'evidence').
    * repairs words split across lines:  "recommenda-\ntions" -> "recommendations" (real compounds keep the hyphen)
    * re-joins lines the PDF wrapped mid-sentence/mid-bullet, keeps headings and new bullets on their own lines
    * normalizes spaces inside lines and removes empty-line runs"""
    t = ODD_SPACES.sub(" ", (text or "").replace("\r\n", "\n").replace("\r", "\n"))

    def dehyphen(m: re.Match) -> str:
        tail = m.group(2)
        return m.group(1) + ("-" if tail.lower() in COMPOUND_TAILS else "") + tail
    t = re.sub(r"([A-Za-z]{2,})-[ \t]*\n[ \t]*([a-z]+)", dehyphen, t)
    out: list[str] = []
    for raw in t.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            continue
        prev = out[-1] if out else ""
        continuation = (prev and line[0] not in BULLETS and not prev.endswith((".", ":", "!", "?"))
                        and (line[0].islower() or prev.endswith((",", ";", "&", "and", "or", "—", "–"))))
        if continuation:
            out[-1] = prev + " " + line
        else:
            out.append(line)
    return "\n".join(out)


def is_junk_skills(cell: str | None) -> bool:
    return bool(cell) and bool(SKILLS_JUNK.search(cell))
