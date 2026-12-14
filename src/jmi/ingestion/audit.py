"""Phase 1 — Data audit.

Streams the three CSVs in chunks (never the whole file in RAM) and writes a Markdown
data-quality report to reports/data_quality.md.

What it measures and why:
* row counts / columns   -> confirm the schema matches what the code expects
* null rates             -> decide which columns are usable
* duplicate job_link     -> decide the dedup rule before loading
* join coverage          -> how many postings have skills and summaries (we report, never silently drop)
* title & skill profile  -> informs the scope (which role families to keep)

Usage:  python -m jmi.ingestion.audit
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd

from jmi.cleaning import text_rules as R
from jmi.config import (
    POSTINGS_FILE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SKILLS_FILE,
    SUMMARY_FILE,
)

CHUNK = 200_000


def profile_file(path: Path, text_col: str | None = None) -> dict:
    rows, nulls, links, dup_links = 0, Counter(), set(), 0
    columns: list[str] = []
    text_lengths: list[int] = []
    for chunk in pd.read_csv(path, chunksize=CHUNK, dtype="string", keep_default_na=True):
        columns = list(chunk.columns)
        rows += len(chunk)
        nulls.update(chunk.isna().sum().to_dict())
        for c in chunk.columns:
            nulls[c] += int((chunk[c].str.strip() == "").sum())
        for link in chunk["job_link"].dropna():
            if link in links:
                dup_links += 1
            else:
                links.add(link)
        if text_col and text_col in chunk:
            text_lengths.extend(chunk[text_col].dropna().str.len().tolist()[:50_000])
    return {"path": path, "rows": rows, "columns": columns, "nulls": dict(nulls), "links": links,
            "dup_links": dup_links, "text_lengths": pd.Series(text_lengths, dtype="float")}


def summary_quality(path: Path) -> dict:
    """Real-data quirks in job_summary.csv (see jmi/cleaning/text_rules.py)."""
    q = Counter()
    seen: set[bytes] = set()
    words: list[int] = []
    for chunk in pd.read_csv(path, chunksize=CHUNK, dtype="string", usecols=["job_summary"]):
        for t in chunk["job_summary"].dropna():
            q["n"] += 1
            q["show_more_trailer"] += bool(R.SHOW_MORE.search(t))
            q["crlf"] += "\r\n" in t
            q["odd_spaces"] += bool(R.ODD_SPACES.search(t))
            q["email"] += bool(R.EMAIL.search(t))
            q["phone"] += bool(R.PHONE.search(t))
            q["salary_mention"] += bool(R.SALARY.search(t))
            h = hashlib.md5(R.clean_summary(t).lower().encode("utf-8")).digest()[:8]
            if h in seen:
                q["duplicate_text"] += 1
            else:
                seen.add(h)
            if len(words) < 200_000:
                words.append(len(t.split()))
    q["distinct_texts"] = len(seen)
    return {"counts": q, "words": pd.Series(words, dtype="float")}


def skills_junk(path: Path) -> Counter:
    q = Counter()
    examples: list[str] = []
    for chunk in pd.read_csv(path, chunksize=CHUNK, dtype="string"):
        for cell in chunk["job_skills"].fillna(""):
            q["rows"] += 1
            if R.is_junk_skills(cell):
                q["junk_rows"] += 1
                if len(examples) < 3:
                    examples.append(cell[:140])
            q["long_fragments"] += sum(len(s.strip()) > 100 for s in cell.split(","))
    q["examples"] = examples
    return q


def date_formats(path: Path) -> dict:
    fmt = Counter()
    dates: list[str] = []
    for chunk in pd.read_csv(path, chunksize=CHUNK, dtype="string", usecols=["first_seen", "got_summary", "got_ner"]):
        for d in chunk["first_seen"].fillna(""):
            fmt["iso" if R.ISO_DATE.match(d) else "m/d/yyyy (Excel re-save)" if R.US_DATE.match(d) else "other/empty"] += 1
        iso = pd.to_datetime(chunk["first_seen"], errors="coerce", format="mixed")
        dates += [iso.min(), iso.max()]
        fmt["got_summary=f"] += int((chunk["got_summary"] == "f").sum())
        fmt["got_ner=f"] += int((chunk["got_ner"] == "f").sum())
    d = pd.Series(dates).dropna()
    return {"formats": fmt, "min": d.min() if len(d) else None, "max": d.max() if len(d) else None}


def title_profile(path: Path, top: int = 25) -> Counter:
    c: Counter = Counter()
    for chunk in pd.read_csv(path, chunksize=CHUNK, usecols=["job_title"], dtype="string"):
        c.update(chunk["job_title"].dropna().str.strip().str.lower())
    return Counter(dict(c.most_common(top)))


def skills_profile(path: Path, top: int = 30) -> tuple[Counter, pd.Series]:
    c: Counter = Counter()
    per_job: list[int] = []
    for chunk in pd.read_csv(path, chunksize=CHUNK, dtype="string"):
        lists = chunk["job_skills"].fillna("").str.split(",")
        for lst in lists:
            items = [s.strip().lower() for s in lst if s.strip()]
            per_job.append(len(items))
            c.update(items)
    return Counter(dict(c.most_common(top))), pd.Series(per_job)


def pct(a: int, b: int) -> str:
    return f"{(100 * a / b):.1f}%" if b else "n/a"


def build_report(raw_dir: Path) -> str:
    P = profile_file(raw_dir / POSTINGS_FILE)
    S = profile_file(raw_dir / SKILLS_FILE)
    M = profile_file(raw_dir / SUMMARY_FILE, text_col="job_summary")
    titles = title_profile(raw_dir / POSTINGS_FILE)
    SQ = summary_quality(raw_dir / SUMMARY_FILE)
    JQ = skills_junk(raw_dir / SKILLS_FILE)
    DF = date_formats(raw_dir / POSTINGS_FILE)
    top_skills, skills_per_job = skills_profile(raw_dir / SKILLS_FILE)

    n_post = len(P["links"])
    lines = ["# Data-quality report", "",
             "Generated by `python -m jmi.ingestion.audit`. Re-run after every new download.", "",
             "## 1. Files", "", "| File | Rows | Unique job_link | Duplicate job_link rows | Columns |",
             "|---|---|---|---|---|"]
    for d in (P, S, M):
        lines.append(f"| `{d['path'].name}` | {d['rows']:,} | {len(d['links']):,} | {d['dup_links']:,} | "
                     f"{', '.join(d['columns'])} |")

    lines += ["", "## 2. Null / empty rates", ""]
    for d in (P, S, M):
        found = ", ".join(f"`{c}` {pct(v, d['rows'])}" for c, v in d["nulls"].items() if v)
        lines.append(f"**{d['path'].name}**: {found or 'no nulls or empty strings'}")
        lines.append("")

    both = P["links"] & S["links"] & M["links"]
    lines += ["## 3. Join coverage (by job_link)", "",
              "| Check | Count | Share of unique postings |", "|---|---|---|",
              f"| Postings with a skills row | {len(P['links'] & S['links']):,} | {pct(len(P['links'] & S['links']), n_post)} |",
              f"| Postings with a summary row | {len(P['links'] & M['links']):,} | {pct(len(P['links'] & M['links']), n_post)} |",
              f"| Postings with both | {len(both):,} | {pct(len(both), n_post)} |",
              f"| Skills rows with NO posting (orphans) | {len(S['links'] - P['links']):,} | – |",
              f"| Summary rows with NO posting (orphans) | {len(M['links'] - P['links']):,} | – |", ""]

    tl = M["text_lengths"]
    if len(tl):
        lines += ["## 4. Summary text length (characters, sample)", "",
                  f"min {tl.min():.0f} · median {tl.median():.0f} · p95 {tl.quantile(.95):.0f} · max {tl.max():.0f}", "",
                  "Transformer models read ~512 tokens (~2,000–2,500 characters). Longer texts must be chunked "
                  "or truncated — see docs/04_neural_nlp.md.", ""]

    c, n = SQ["counts"], max(SQ["counts"]["n"], 1)
    w = SQ["words"]
    lines += ["## 4b. Summary text quirks (all handled by `core.clean_summary`)", "",
              "| Check | Summaries | Share | What the pipeline does |", "|---|---|---|---|",
              f"| ends with scraped \"Show more / Show less\" | {c['show_more_trailer']:,} | {pct(c['show_more_trailer'], n)} | removed |",
              f"| Windows line breaks (\\r\\n) | {c['crlf']:,} | {pct(c['crlf'], n)} | collapsed to spaces |",
              f"| non-breaking / narrow spaces | {c['odd_spaces']:,} | {pct(c['odd_spaces'], n)} | replaced by spaces |",
              f"| contains an e-mail address | {c['email']:,} | {pct(c['email'], n)} | redacted to [email] |",
              f"| contains a phone number | {c['phone']:,} | {pct(c['phone'], n)} | redacted to [phone] |",
              f"| **exact duplicate of another summary** | {c['duplicate_text']:,} | {pct(c['duplicate_text'], n)} | "
              "kept as postings; de-duplicated for NLP splits, annotation and ranking (`text_hash`) |",
              f"| mentions pay ($, £, €) | {c['salary_mention']:,} | {pct(c['salary_mention'], n)} | not used yet (possible extension) |",
              "", f"Words per summary: median {w.median():.0f} · p90 {w.quantile(.9):.0f} · "
              f"over ~380 words (more than 512 tokens) {pct(int((w > 380).sum()), len(w))}. Long texts are why "
              "the NER model and embeddings use overlapping windows / chunks.", "",
              "## 4c. Junk in job_skills.csv", "",
              f"Rows holding an extraction error message instead of skills: **{JQ['junk_rows']:,}** "
              f"({pct(JQ['junk_rows'], JQ['rows'])}). These are treated as \"no skills\". "
              f"Skill fragments longer than 100 characters (dropped): {JQ['long_fragments']:,}.", ""]
    lines += [f"- example: `{e}`" for e in JQ["examples"]]
    f = DF["formats"]
    lines += ["", "## 4d. Dates and processing flags (postings file)", "",
              ", ".join(f"{k}: {v:,}" for k, v in f.items()), "",
              f"`first_seen` range: **{DF['min']} → {DF['max']}**. If this spans only days/weeks, do not draw trends.", ""]

    lines += ["## 5. Skills per posting", "",
              f"mean {skills_per_job.mean():.1f} · median {skills_per_job.median():.0f} · "
              f"zero-skill rows {int((skills_per_job == 0).sum()):,}", "",
              "## 6. Most common raw skills (lower-cased, before normalization)", "",
              "| Skill | Postings |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" for k, v in top_skills.items()]
    lines += ["", "## 7. Most common titles (lower-cased)", "", "| Title | Postings |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" for k, v in titles.items()]
    lines += ["", "## 8. Decisions this report should drive", "",
              "- Dedup rule: keep one row per `job_link` (first occurrence).",
              "- Scope: choose role families from section 7 (see `config/roles.yaml`).",
              "- Postings without a summary can still be used for SQL skill analytics, but not for NLP.",
              "- Orphan skill/summary rows are kept in `raw.*` but never reach `core.*`.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "data_quality.md")
    a = ap.parse_args()
    report = build_report(a.raw_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report, encoding="utf-8")
    print(f"Report written to {a.out}")


if __name__ == "__main__":
    main()
