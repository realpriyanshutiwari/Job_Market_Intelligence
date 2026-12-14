"""Phase 2 — Build the core layer from raw.

Steps:
1. Create core/nlp tables (idempotent DDL).
2. Load the curated skill taxonomy -> core.skills, core.skill_aliases, core.skill_prerequisites.
3. Map every distinct title to (role_family, seniority) in Python -> core.title_map.
   (Regex rules are easier to write, test and review in Python/YAML than in SQL.)
4. Run sql/10_transform_core.sql (the heavy, set-based work runs inside PostgreSQL).
5. Log counts to meta.etl_runs.

Usage:  python -m jmi.cleaning.transform
        python -m jmi.cleaning.transform --rebuild
"""
from __future__ import annotations

import argparse
import io
import json

import pandas as pd

from jmi.config import CONFIG_DIR, SQL_DIR
from jmi.db import connect_raw, run_sql_file


def load_taxonomy(conn) -> int:
    tax = pd.read_csv(CONFIG_DIR / "skills_taxonomy.csv", dtype="string").fillna("")
    with conn.cursor() as cur:
        for r in tax.itertuples():
            effort = float(r.effort_weeks) if r.effort_weeks else None
            cur.execute(
                """INSERT INTO core.skills (canonical_name, category, in_taxonomy, effort_weeks)
                   VALUES (%s, %s, TRUE, %s)
                   ON CONFLICT (canonical_name) DO UPDATE
                   SET category = EXCLUDED.category, in_taxonomy = TRUE, effort_weeks = EXCLUDED.effort_weeks
                   RETURNING skill_id""",
                (r.canonical_name, r.category, effort))
            sid = cur.fetchone()[0]
            aliases = {r.canonical_name.lower()} | {a.strip().lower() for a in r.aliases.split("|") if a.strip()}
            for al in aliases:
                cur.execute("""INSERT INTO core.skill_aliases (alias, skill_id) VALUES (%s, %s)
                               ON CONFLICT (alias) DO UPDATE SET skill_id = EXCLUDED.skill_id""", (al, sid))
        cur.execute("DELETE FROM core.skill_prerequisites")
        for r in tax.itertuples():
            for pre in [p.strip() for p in r.prerequisites.split("|") if p.strip()]:
                cur.execute("""INSERT INTO core.skill_prerequisites (skill_id, prereq_skill_id)
                               SELECT a.skill_id, b.skill_id FROM core.skills a, core.skills b
                               WHERE a.canonical_name = %s AND b.canonical_name = %s
                               ON CONFLICT DO NOTHING""", (r.canonical_name, pre))
    return len(tax)


def build_title_map(conn) -> int:
    rows = conn.execute(
        "SELECT DISTINCT lower(regexp_replace(trim(coalesce(job_title,'')), '\\s+', ' ', 'g')) "
        "FROM raw.linkedin_job_postings_raw").fetchall()
    titles = pd.DataFrame(rows, columns=["title_clean"])
    titles = titles[titles["title_clean"] != ""]
    from jmi.nlp.title_classifier import NO_SIGNAL, get_title_classifier
    pred = get_title_classifier().predict(titles["title_clean"].tolist())
    titles["role_family"] = pred["role_family"].to_numpy()
    titles["seniority"] = [None if s == NO_SIGNAL else s for s in pred["seniority"]]
    titles["method"] = "neural"
    with conn.cursor() as cur:
        cur.execute("TRUNCATE core.title_map")
        with cur.copy("COPY core.title_map (title_clean, role_family, seniority, method) FROM STDIN WITH (FORMAT csv)") as cp:
            buf = io.StringIO()
            titles.to_csv(buf, index=False, header=False)
            cp.write(buf.getvalue())
    return len(titles)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    for f in ("01_create_schemas.sql", "03_core_tables.sql", "04_nlp_tables.sql"):
        run_sql_file(SQL_DIR / f)

    with connect_raw() as conn:
        if a.rebuild:
            conn.execute("TRUNCATE core.jobs, core.companies, core.skills, core.title_map RESTART IDENTITY CASCADE")
        run_id = conn.execute("INSERT INTO meta.etl_runs (step) VALUES ('transform_core') RETURNING run_id").fetchone()[0]
        n_tax = load_taxonomy(conn)
        n_titles = build_title_map(conn)
        conn.execute((SQL_DIR / "10_transform_core.sql").read_text(encoding="utf-8"))
        stats = dict(zip(
            ["raw_postings", "jobs", "in_scope_jobs", "descriptions", "job_skill_links", "skills", "taxonomy_skills"],
            conn.execute("""SELECT (SELECT count(*) FROM raw.linkedin_job_postings_raw),
                                   (SELECT count(*) FROM core.jobs),
                                   (SELECT count(*) FROM core.jobs WHERE role_family <> 'Other'),
                                   (SELECT count(*) FROM core.job_descriptions),
                                   (SELECT count(*) FROM core.job_skills WHERE source = 'linkedin_list'),
                                   (SELECT count(*) FROM core.skills),
                                   (SELECT count(*) FROM core.skills WHERE in_taxonomy)""").fetchone()))
        stats.update(taxonomy_rows=n_tax, distinct_titles=n_titles)
        conn.execute("UPDATE meta.etl_runs SET finished_at = now(), rows_in = %s, rows_out = %s, details = %s "
                     "WHERE run_id = %s", (stats["raw_postings"], stats["jobs"], json.dumps(stats), run_id))
        conn.commit()
    for k, v in stats.items():
        print(f"  {k:<18} {v:>10,}")


if __name__ == "__main__":
    main()
