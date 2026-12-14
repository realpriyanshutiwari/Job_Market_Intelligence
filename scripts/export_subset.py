"""Cut a small, CONSISTENT subset of the 1.3M LinkedIn dataset that is easy to share or upload.

Why not just take the first 20,000 rows?
* The file is not ordered by job type: the first rows are nurses, cashiers, store managers... almost no data roles.
* The three files are not in the same order, so the first 20K rows of each would barely overlap.

What this script does instead:
1. Reads linkedin_job_postings.csv in chunks (never the whole file in memory).
2. Keeps only data-role titles (same rules as config/roles.yaml) that have a summary and skills
   (got_summary = 't' and got_ner = 't').
3. Picks N of them by hashing job_link: reproducible, spread across the whole file, and the role mix
   stays proportional to the real market (important for demand statistics).
4. Writes the SAME job_links from all three files, then zips them.

Needs only Python + pandas. Run it next to the downloaded files:
    python scripts/export_subset.py --raw-dir data/raw --n 20000
Output: data/subset/ (3 CSVs) and data/subset_20000.zip
"""
from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

ROLE_RULES = [
    ("ML Engineer", [r"machine learning engineer", r"\bml engineer", r"mlops", r"ai engineer", r"deep learning engineer",
                     r"nlp engineer", r"computer vision engineer", r"llm engineer", r"machine learning platform",
                     r"ml infrastructure", r"software engineer.*(machine learning|\bml\b|\bai\b)"]),
    ("Data Scientist", [r"data scien", r"applied scientist", r"research scientist.*(ml|machine learning|ai)",
                        r"machine learning scientist", r"decision scien"]),
    ("Data Engineer", [r"data engineer", r"etl developer", r"big data", r"data platform engineer", r"data pipeline",
                       r"data integration engineer", r"data warehouse (engineer|developer)", r"spark developer"]),
    ("Analytics Engineer", [r"analytics engineer"]),
    ("BI Analyst", [r"business intelligence", r"\bbi\b", r"tableau developer", r"looker developer", r"power bi",
                    r"reporting analyst", r"reporting (&|and) analytics"]),
    ("Data Analyst", [r"data analyst", r"analytics analyst", r"product analyst", r"marketing analyst",
                      r"business analyst.*data", r"quantitative analyst", r"analyst.*data", r"data analytics",
                      r"insights analyst", r"data quality analyst"]),
]
COMPILED = [(name, re.compile("|".join(p))) for name, p in ROLE_RULES]
FILES = ("linkedin_job_postings.csv", "job_skills.csv", "job_summary.csv")
CHUNK = 100_000


def role_of(title: str) -> str:
    t = (title or "").lower()
    for name, rx in COMPILED:
        if rx.search(t):
            return name
    return "Other"


def frac(key: str) -> float:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:12], 16) / 16**12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/subset"))
    ap.add_argument("--n", type=int, default=20_000, help="number of postings to keep")
    ap.add_argument("--keep-incomplete", action="store_true", help="also keep postings without summary/skills")
    a = ap.parse_args()

    print("1/3 scanning postings ...")
    cand, roles_all = [], Counter()
    for ch in pd.read_csv(a.raw_dir / FILES[0], chunksize=CHUNK, dtype="string",
                          usecols=["job_link", "job_title", "got_summary", "got_ner"]):
        ch = ch.dropna(subset=["job_link"])
        ch["role"] = ch["job_title"].fillna("").map(role_of)
        ch = ch[ch["role"] != "Other"]
        roles_all.update(ch["role"])
        if not a.keep_incomplete:
            ch = ch[(ch["got_summary"] == "t") & (ch["got_ner"] == "t")]
        cand.append(ch[["job_link", "role"]])
    cand_df = pd.concat(cand).drop_duplicates("job_link")
    print(f"   data-role postings in the full file: {sum(roles_all.values()):,}  "
          f"(with summary+skills: {len(cand_df):,})")
    for r, c in roles_all.most_common():
        print(f"     {r:<20} {c:>8,}")

    cand_df["f"] = cand_df["job_link"].map(frac)
    keep_df = cand_df.nsmallest(min(a.n, len(cand_df)), "f")
    keep = set(keep_df["job_link"])
    print(f"   keeping {len(keep):,}:", {k: int(v) for k, v in keep_df["role"].value_counts().items()})

    a.out_dir.mkdir(parents=True, exist_ok=True)
    for i, fname in enumerate(FILES):
        if i:
            print(f"{i + 1}/3 filtering {fname} ...")
        out = a.out_dir / fname
        out.unlink(missing_ok=True)
        n = 0
        for ch in pd.read_csv(a.raw_dir / fname, chunksize=CHUNK, dtype="string", keep_default_na=False):
            ch = ch[ch["job_link"].isin(keep)].drop_duplicates("job_link")
            ch.to_csv(out, mode="a", header=not out.exists(), index=False)
            n += len(ch)
        print(f"   {fname:<28} {n:>8,} rows  {out.stat().st_size / 1e6:6.1f} MB")

    zpath = a.out_dir.parent / f"subset_{len(keep)}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for fname in FILES:
            z.write(a.out_dir / fname, arcname=fname)
    print(f"\nDone -> {zpath}  ({zpath.stat().st_size / 1e6:.1f} MB zipped)")


if __name__ == "__main__":
    main()
