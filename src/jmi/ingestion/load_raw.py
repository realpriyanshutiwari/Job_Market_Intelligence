"""Phase 2 — Load the three CSVs into raw.* tables.

Design choices (see docs/02_database_and_etl.md for the full reasoning):
* Streams each file in chunks: memory stays flat whether the file is 50 MB or 5 GB.
* Uses PostgreSQL COPY (not pandas.to_sql): typically 10–50x faster for bulk loads.
* Validates the header first and fails loudly on schema drift.
* Full refresh: TRUNCATE + reload in one transaction, so a rerun never duplicates rows and a
  crash halfway leaves the previous good load in place.
* If data/processed/subset_links.csv exists (and --full is not given), only those job_links are loaded.

Usage:  python -m jmi.ingestion.load_raw
        python -m jmi.ingestion.load_raw --full
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd

from jmi.config import (
    POSTINGS_FILE,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    SKILLS_FILE,
    SQL_DIR,
    SUMMARY_FILE,
)
from jmi.db import connect_raw, run_sql_file

TABLES = {
    POSTINGS_FILE: ("raw.linkedin_job_postings_raw",
                    ["job_link", "last_processed_time", "got_summary", "got_ner", "is_being_worked", "job_title",
                     "company", "job_location", "first_seen", "search_city", "search_country", "search_position",
                     "job_level", "job_type"]),
    SKILLS_FILE: ("raw.job_skills_raw", ["job_link", "job_skills"]),
    SUMMARY_FILE: ("raw.job_summary_raw", ["job_link", "job_summary"]),
}


def check_header(path: Path, expected: list[str]) -> None:
    actual = pd.read_csv(path, nrows=0).columns.tolist()
    missing = set(expected) - set(actual)
    if missing:
        raise ValueError(f"{path.name}: missing expected columns {sorted(missing)}. Found: {actual}. "
                         "The dataset version may differ — update TABLES and sql/02_raw_tables.sql.")
    extra = set(actual) - set(expected)
    if extra:
        print(f"  note: {path.name} has extra columns that will be ignored: {sorted(extra)}")


def load_file(path: Path, table: str, cols: list[str], keep: set[str] | None, chunksize: int) -> int:
    check_header(path, cols)
    copy_sql = f"COPY {table} ({', '.join(cols)}, _source_row) FROM STDIN WITH (FORMAT csv)"
    loaded, row_offset = 0, 0
    with connect_raw() as conn:
        conn.execute(f"TRUNCATE {table}")
        with conn.cursor() as cur, cur.copy(copy_sql) as copy:
            for chunk in pd.read_csv(path, chunksize=chunksize, dtype="string", usecols=cols):
                chunk["_source_row"] = range(row_offset + 2, row_offset + 2 + len(chunk))
                row_offset += len(chunk)
                if keep is not None:
                    chunk = chunk[chunk["job_link"].isin(keep)]
                if chunk.empty:
                    continue
                buf = io.StringIO()
                chunk[cols + ["_source_row"]].to_csv(buf, index=False, header=False)
                copy.write(buf.getvalue())
                loaded += len(chunk)
        conn.commit()
    return loaded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="ignore subset_links.csv and load every row")
    ap.add_argument("--chunksize", type=int, default=50_000)
    a = ap.parse_args()

    run_sql_file(SQL_DIR / "01_create_schemas.sql")
    run_sql_file(SQL_DIR / "02_raw_tables.sql")

    subset_path = PROCESSED_DIR / "subset_links.csv"
    keep = None
    if not a.full and subset_path.exists():
        keep = set(pd.read_csv(subset_path, dtype="string")["job_link"])
        print(f"Loading subset of {len(keep):,} job_links (use --full to load everything)")

    for fname, (table, cols) in TABLES.items():
        t0 = time.time()
        n = load_file(RAW_DATA_DIR / fname, table, cols, keep, a.chunksize)
        print(f"  {fname:<28} -> {table:<32} {n:>10,} rows  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
