"""Phase 1 — Choose a reproducible working subset.

1. Stream linkedin_job_postings.csv.
2. Keep titles that map to an in-scope role family (config/roles.yaml).
3. Deterministically sample by hashing job_link (NOT random.sample): the same link is always
   in or out of the subset, regardless of file order, machine, or pandas version.
4. Write data/processed/subset_links.csv, which the loader uses as a filter.

Usage:  python -m jmi.ingestion.select_subset --target 40000
"""
from __future__ import annotations

import argparse
import hashlib

import pandas as pd

from jmi.config import POSTINGS_FILE, PROCESSED_DIR, RAW_DATA_DIR
from jmi.nlp.title_classifier import get_title_classifier


def stable_fraction(key: str) -> float:
    """Map a string to a stable number in [0, 1)."""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:12], 16) / 16**12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=40_000, help="approximate number of postings to keep")
    ap.add_argument("--all", action="store_true", help="keep every in-scope posting (no sampling)")
    a = ap.parse_args()

    clf = get_title_classifier()
    in_scope = []
    for chunk in pd.read_csv(RAW_DATA_DIR / POSTINGS_FILE, chunksize=200_000, dtype="string",
                             usecols=["job_link", "job_title"]):
        chunk = chunk.dropna(subset=["job_link"]).drop_duplicates("job_link")
        fam = pd.Series(clf.predict(chunk["job_title"].fillna("").str.lower().tolist())["role_family"].to_numpy(),
                        index=chunk.index)
        in_scope.append(chunk.loc[fam != "Other", ["job_link"]].assign(role_family=fam[fam != "Other"]))
    df = pd.concat(in_scope).drop_duplicates("job_link")
    total = len(df)
    if not a.all and total > a.target:
        frac = a.target / total
        df = df[df["job_link"].map(stable_fraction) < frac]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "subset_links.csv", index=False)
    print(f"In-scope postings: {total:,}; kept {len(df):,}")
    print(df["role_family"].value_counts().to_string())


if __name__ == "__main__":
    main()
