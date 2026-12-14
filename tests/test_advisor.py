"""Resume advisor: pure-text helpers (no database) + an end-to-end check against the database when available."""
import pytest

from jmi.ranking.advisor import (
    career_stage,
    estimate_years,
    resume_checks,
    seniority_from_years,
)


def test_years_from_date_ranges_ignore_education(stub_resume_classifiers):
    text = ("EXPERIENCE\nData Engineer, Acme — Jun 2022 to Present\nAnalyst, Globex — Jan 2021 – May 2022\n"
            "EDUCATION\nB.Tech Computer Science, VIT University, 2016 - 2020")
    assert estimate_years(text, current_year=2026.0) == pytest.approx(5.0, abs=0.2)


def test_education_lines_never_count_even_without_headings(stub_resume_classifiers):
    assert estimate_years("Indian Institute of Technology 2022 - 2026", current_year=2026.0) is None


def test_overlapping_jobs_are_not_double_counted(stub_resume_classifiers):
    text = "EXPERIENCE\nConsultant 2018 - 2022\nFreelance 2020 - 2021"
    assert estimate_years(text, current_year=2026.0) == pytest.approx(5.0, abs=0.1)


def test_stated_years_and_no_signal(stub_resume_classifiers):
    assert estimate_years("SUMMARY\nAnalyst with 6+ years of experience in SQL") == 6
    assert estimate_years("I like data and Python") is None
    assert seniority_from_years(1) == "Junior" and seniority_from_years(3) == "Mid" and seniority_from_years(10) == "Lead"


def test_career_stage_uses_years_then_the_neural_classifier(stub_resume_classifiers):
    assert career_stage("anything", 6.0) == "Senior"
    assert career_stage("Final-year student in data science", None) == "Junior"
    assert career_stage("Analyst at a bank", None) is None


def test_resume_checks_flag_missing_sections_bullets_and_links(stub_resume_classifiers):
    weak = "EXPERIENCE\n" + "Worked on data things with Python and SQL for the team every week.\n" * 3
    names = {c["check"] for c in resume_checks(weak)}
    assert {"Dedicated Skills section", "Achievements vs duties", "Links to your work"} <= names
    strong = ("SKILLS\nPython, SQL\nPROJECTS\nChurn model, github.com/me/churn\nEXPERIENCE\n"
              "Cut report time by 40% for the finance team.\nBuilt dashboards used by 40 sales managers daily.\n"
              "Improved model AUC from 0.71 to 0.83 on the churn dataset.\n") + "More detail about the work. " * 40
    got = {c["check"] for c in resume_checks(strong)}
    assert not {"Dedicated Skills section", "Achievements vs duties", "Links to your work"} & got


def test_placeholder_links_are_flagged(stub_resume_classifiers):
    checks = {c["check"]: c for c in resume_checks("SKILLS\nSQL\nlinkedin.com/in/YOUR-PROFILE")}
    assert "Links point to placeholders" in checks


try:
    from jmi.db import connect_raw
    with connect_raw() as _c:
        _c.execute("SELECT 1 FROM analytics.skill_demand LIMIT 1")
    DB_OK = True
except Exception:  # noqa: BLE001
    DB_OK = False


@pytest.mark.skipif(not DB_OK, reason="needs the database with analytics built")
def test_advisor_end_to_end():
    from jmi.ranking.advisor import advise
    from jmi.ranking.matcher import JobMatcher
    text = ("Data Engineer, Acme — Jun 2022 to Present. Built Airflow DAGs from Kafka into Snowflake, "
            "PySpark on Databricks, dbt models. SKILLS Python, SQL, Airflow, Kafka, Snowflake, dbt, Docker")
    a = advise(text, JobMatcher())
    assert a.roles[0].role in ("Data Engineer", "Analytics Engineer", "ML Engineer")
    assert a.openings["text_hash"].is_unique and a.openings["job_link"].str.startswith("http").all()
    adds = dict(zip(a.additions["skill"], a.additions["action"]))
    assert adds.get("AWS") != "Add the keyword"
    assert "## What to add to your resume" in a.to_markdown()
