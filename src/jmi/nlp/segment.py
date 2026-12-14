"""Neural text understanding at sentence/line level (few-shot prototype classifiers, nlp/prototypes.py).
No rule-based fallbacks: every decision below is made by the sentence encoder + prototypes.

1. Job summaries -> keep requirement/responsibility sentences (`focus_text`) for the job embeddings.
2. Resume lines -> section (experience / education / skills / projects / summary / certifications / activities /
   contact). Headings are just short lines the model classifies like any other; a small bonus for staying in the
   previous line's section (sequence smoothing, a decoding step) lets lines under a heading follow it.
3. Resume bullets -> achievement / duty / title_or_header.
4. Career stage (fresher vs experienced) from the opening/summary lines, used when the resume has no work dates.

    python -m jmi.nlp.segment jobs
"""
from __future__ import annotations

import os
import re

import numpy as np

from jmi.nlp.prototypes import classifier, seeds

SECTION_STICKINESS = float(os.getenv("SECTION_STICKINESS", 0.06))


def split_sentences(text: str) -> list[str]:
    """Tokenization (preprocessing): split on line breaks, sentence ends and bullet markers."""
    parts = re.split(r"[\r\n]+|(?<=[.!?;])\s+|\s+[•●▪◦\-–]\s+", text or "")
    return [p.strip(" -•●▪◦–") for p in parts if 3 <= len(p.split()) <= 60]


def _lines(text: str) -> list[str]:
    return [l.strip(" •●▪◦-–\t") for l in re.split(r"[\r\n]+", text or "") if l.strip(" •●▪◦-–\t")]


def focus_text(text: str) -> tuple[str, float]:
    """(text without boilerplate sentences, share of sentences removed)."""
    sents = split_sentences(text)
    if not sents:
        return text, 0.0
    clf = classifier("job_sentence")
    keep_labels = set(seeds()["job_sentence"]["keep"])
    keep = [s for s, (lab, _) in zip(sents, clf.predict(sents)) if lab in keep_labels]
    if not keep:
        return text, 0.0
    return " ".join(keep), round(1 - len(keep) / len(sents), 3)


def resume_sections(text: str) -> list[tuple[str, str]]:
    """[(line, section)] for every non-empty line, by the neural line classifier with sequence smoothing."""
    lines = _lines(text)
    if not lines:
        return []
    clf = classifier("resume_section")
    S = clf.scores(lines)
    labels, prev = [], None
    for row in S:
        row = row.copy()
        if prev is not None:
            row[prev] += SECTION_STICKINESS
        prev = int(np.argmax(row))
        labels.append(clf.labels[prev])
    return list(zip(lines, labels))


def sections_present(text: str) -> set[str]:
    return {s for _, s in resume_sections(text)}


def lines_in(text: str, sections: set[str]) -> list[str]:
    return [l for l, s in resume_sections(text) if s in sections]


def classify_bullets(text: str) -> list[tuple[str, str, float]]:
    """[(line, 'achievement'|'duty', confidence)] for experience/project/activity lines (titles/headers dropped)."""
    lines = [l for l in lines_in(text, {"experience", "projects", "activities"}) if len(l.split()) >= 5]
    preds = classifier("bullet").predict(lines)
    return [(l, lab, round(score, 3)) for l, (lab, score) in zip(lines, preds) if lab != "title_or_header"]


def career_stage_neural(text: str) -> tuple[str, float]:
    """('fresher'|'experienced', confidence) from summary lines (or the first content lines if no summary)."""
    sec = resume_sections(text)
    summary = [l for l, s in sec if s == "summary" and len(l.split()) >= 5]
    probe = summary or [l for l, s in sec if s not in ("contact",) and len(l.split()) >= 5][:3]
    if not probe:
        return "experienced", 0.0
    lab, score = classifier("career_stage").predict([" ".join(probe)])[0]
    return lab, score


def run_jobs(batch: int = 500) -> None:
    # Distinct summaries ek hi baar process hoti hain, duplicate ads se repeat work nahi hota.
    from jmi.db import connect_raw, query_df
    df = query_df("SELECT DISTINCT ON (text_hash) text_hash, cleaned_text FROM core.job_descriptions ORDER BY text_hash, job_id")
    rows = []
    for i in range(0, len(df), batch):
        for h, t in zip(df["text_hash"].iloc[i:i + batch], df["cleaned_text"].iloc[i:i + batch]):
            ft, share = focus_text(t)
            rows.append((ft, share, h))
        print(f"  {min(i + batch, len(df)):,}/{len(df):,} distinct summaries", end="\r")
    with connect_raw() as conn:
        with conn.cursor() as cur:
            cur.executemany("UPDATE core.job_descriptions SET focus_text = %s, boilerplate_share = %s WHERE text_hash = %s", rows)
        conn.commit()
    s = query_df("SELECT avg(boilerplate_share) a, avg(length(focus_text)::float / nullif(length(cleaned_text), 0)) r "
                 "FROM core.job_descriptions").iloc[0]
    print(f"\nfocus_text built (neural): on average {s['a']:.0%} of sentences removed as boilerplate, "
          f"{s['r']:.0%} of characters kept")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "jobs":
        run_jobs()
    else:
        print(__doc__)
