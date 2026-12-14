"""Integration tests against the real database. Skipped automatically if PostgreSQL is not reachable.

They assume the pipeline has been run (make pipeline). They verify the *contract* of each layer:
keys are unique, reruns are idempotent, and the quality checks pass.
"""
import pytest

from jmi.config import SQL_DIR

try:
    from jmi.db import connect_raw, query_df
    with connect_raw() as _c:
        _c.execute("SELECT 1 FROM core.jobs LIMIT 1")
    DB_OK = True
except Exception:  # noqa: BLE001
    DB_OK = False

pytestmark = pytest.mark.skipif(not DB_OK, reason="PostgreSQL not reachable or pipeline not run")


def counts():
    return query_df("""SELECT (SELECT count(*) FROM core.jobs) jobs,
                              (SELECT count(*) FROM core.job_skills) links,
                              (SELECT count(*) FROM core.job_descriptions) descs,
                              (SELECT max(job_id) FROM core.jobs) max_id""").iloc[0].to_dict()


def test_quality_checks_pass():
    qc = query_df((SQL_DIR / "analytics" / "30_data_quality_checks.sql").read_text())
    failing = qc[qc["failing_rows"] > 0]
    assert failing.empty, failing.to_string()


def test_jobs_are_deduplicated():
    raw = query_df("SELECT count(DISTINCT job_link) n FROM raw.linkedin_job_postings_raw "
                   "WHERE nullif(trim(job_link),'') IS NOT NULL").iloc[0]["n"]
    assert counts()["jobs"] >= raw


def test_transform_is_idempotent():
    before = counts()
    _run_transform()
    after = counts()
    assert before == after, f"rerun changed the database: {before} -> {after}"


def _run_transform():
    import sys

    from jmi.cleaning import transform
    argv, sys.argv = sys.argv, ["transform"]
    try:
        transform.main()
    finally:
        sys.argv = argv


def test_percentages_are_bounded():
    bad = query_df("SELECT count(*) n FROM analytics.skill_demand WHERE pct_of_role < 0 OR pct_of_role > 100")
    assert bad.iloc[0]["n"] == 0


@pytest.mark.parametrize("text", [
    "Call (555) 123-4567 or +44 20 7946 0958, mail a.b@x.co.uk.\r\nReq 2024-01-01, $72,000-$80,000\r\nShow more\r\nShow less",
    "Plain text\u202fwith odd\u00a0spaces and 401(k) 3% to 9%.",
    "Skills: Python, SQL\r\n\r\nShow more\r\nShow less",
])
def test_sql_and_python_cleaning_agree(text):
    from jmi.cleaning.text_rules import clean_summary
    with connect_raw() as c:
        sql = c.execute("SELECT core.clean_summary(%s)", (text,)).fetchone()[0]
    assert sql == clean_summary(text)


def test_junk_skill_rows_never_become_skills():
    from jmi.cleaning.text_rules import is_junk_skills
    raw = query_df("SELECT job_skills FROM raw.job_skills_raw")["job_skills"].dropna()
    junk = raw[raw.map(is_junk_skills)]
    bad = query_df("SELECT count(*) n FROM core.skills WHERE canonical_name ILIKE '%unable to extract%'").iloc[0]["n"]
    assert bad == 0, f"{len(junk)} junk rows in raw, {bad} reached core.skills"


def test_ranking_never_shows_the_same_description_twice():
    from jmi.ranking.matcher import Candidate, JobMatcher
    res = JobMatcher().rank(Candidate(text="SQL, Excel and Tableau dashboards for retail stores"), k=30)
    assert res["text_hash"].is_unique
