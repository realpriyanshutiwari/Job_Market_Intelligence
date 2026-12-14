"""Phase 4 — Build WEAK training labels for the neural skill extractor.

Idea (weak supervision): LinkedIn already lists skills per job (job_skills.csv). We don't know WHERE in
the summary they are mentioned, so we search the text for each listed skill and label those spans.

    label(span) = text span that matches (via alias dictionary or exact string) a skill LISTED for that job

Known noise, and why we accept it:
* A skill mentioned in the text but NOT listed becomes a false "O" (missing label) -> model under-predicts.
* A listed skill written in an unseen way ("PySpark-based ETL") is missed -> same effect.
* We therefore NEVER evaluate on weak labels; evaluation uses hand-annotated gold data only.

Output: data/processed/ner_train.jsonl and ner_dev.jsonl, records {"job_id", "text", "spans": [...]}
Usage:  python -m jmi.nlp.weak_labels --limit 20000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from jmi.config import ANNOTATION_DIR, PROCESSED_DIR
from jmi.db import query_df
from jmi.ingestion.select_subset import stable_fraction
from jmi.skills.dictionary import LEFT, RIGHT, SkillDictionary, load_dictionary


def text_hash(text: str) -> str:
    """Same definition as core.job_descriptions.text_hash: md5 of the lower-cased cleaned text."""
    return hashlib.md5(text.lower().encode("utf-8")).hexdigest()


def gold_links() -> tuple[set[str], set[str]]:
    """job_links AND text hashes of every annotated document. Excluding by link alone is not enough:
    the real data has many postings with identical text, so a 'different' job can be the same document."""
    links: set[str] = set()
    hashes: set[str] = set()
    for p in Path(ANNOTATION_DIR).glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("job_link"):
                    links.add(rec["job_link"])
                if rec.get("text"):
                    hashes.add(text_hash(rec["text"]))
    return links, hashes


def label_document(text: str, listed: list[str], D: SkillDictionary) -> list[dict]:
    listed_canon = {D.normalize(s) or s.strip().lower() for s in listed}
    spans = [{"start": s.start, "end": s.end, "text": s.text, "skill": s.skill}
             for s in D.extract(text) if s.skill in listed_canon]
    for raw in listed:
        raw = raw.strip()
        if len(raw) < 3 or D.normalize(raw):
            continue
        for m in re.finditer(LEFT + re.escape(raw) + RIGHT, text, flags=re.IGNORECASE):
            if all(m.end() <= sp["start"] or m.start() >= sp["end"] for sp in spans):
                spans.append({"start": m.start(), "end": m.end(), "text": m.group(0), "skill": raw.lower()})
    return sorted(spans, key=lambda s: s["start"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20_000)
    ap.add_argument("--dev-fraction", type=float, default=0.1)
    a = ap.parse_args()

    D = load_dictionary()
    exclude, exclude_hashes = gold_links()
    df = query_df("""
        SELECT j.job_id, j.source_job_link, d.cleaned_text, d.text_hash,
               array_agg(js.raw_mention) AS listed
        FROM core.jobs j
        JOIN core.job_descriptions d ON d.job_id = j.job_id
        JOIN core.job_skills js ON js.job_id = j.job_id AND js.source = 'linkedin_list'
        WHERE j.role_family <> 'Other'
        GROUP BY j.job_id, j.source_job_link, d.cleaned_text, d.text_hash
        ORDER BY j.job_id
        LIMIT :lim""", {"lim": a.limit * 2})

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "dev": 0, "skipped_gold": 0, "skipped_duplicate_text": 0, "no_spans": 0}
    seen: set[str] = set()
    with open(PROCESSED_DIR / "ner_train.jsonl", "w", encoding="utf-8") as ftr, \
         open(PROCESSED_DIR / "ner_dev.jsonl", "w", encoding="utf-8") as fdv:
        for r in df.itertuples():
            if n["train"] + n["dev"] >= a.limit:
                break
            if r.source_job_link in exclude or r.text_hash in exclude_hashes:
                n["skipped_gold"] += 1
                continue
            if r.text_hash in seen:
                n["skipped_duplicate_text"] += 1
                continue
            seen.add(r.text_hash)
            spans = label_document(r.cleaned_text, list(r.listed), D)
            if not spans:
                n["no_spans"] += 1
                continue
            split = "dev" if stable_fraction(r.text_hash) < a.dev_fraction else "train"
            (fdv if split == "dev" else ftr).write(
                json.dumps({"job_id": int(r.job_id), "text": r.cleaned_text, "spans": spans}) + "\n")
            n[split] += 1
    print(n)


if __name__ == "__main__":
    main()
