import pytest

from jmi.cleaning.roles import role_family, seniority


@pytest.mark.parametrize("title,expected", [
    ("Senior Machine Learning Engineer", "ML Engineer"),
    ("Data Scientist, Machine Learning", "Data Scientist"),
    ("Big Data Engineer", "Data Engineer"),
    ("Power BI Developer", "BI Analyst"),
    ("Junior Data Analyst", "Data Analyst"),
    ("Registered Nurse", "Other"),
    ("", "Other"),
    (None, "Other"),
])
def test_role_family(title, expected):
    assert role_family(title) == expected


@pytest.mark.parametrize("title,level,expected", [
    ("Senior Data Scientist", None, "Senior"),
    ("Sr. Data Engineer", None, "Senior"),
    ("Lead Data Analyst", None, "Lead"),
    ("Data Analyst II", None, "Mid"),
    ("Data Analyst", "Associate", "Junior"),
    ("Data Analyst", "Mid senior", "Mid"),
])
def test_seniority(title, level, expected):
    assert seniority(title, level) == expected


def test_rules_regression_on_curated_titles():
    """Guard: rule edits must not break titles that were already handled (curated dev set)."""
    from jmi.cleaning.evaluate_titles import load_labels
    df = load_labels()
    df = df[df["source"] == "curated"]
    wrong = df[df["title"].map(role_family) != df["role_family"]]
    assert wrong.empty, wrong.to_string()
