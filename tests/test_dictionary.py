from jmi.skills.dictionary import load_dictionary

D = load_dictionary()


def skills(text):
    return D.extract_skills(text)


def test_aliases_normalize_to_canonical():
    assert D.normalize("  PySpark ") == "Apache Spark"
    assert D.normalize("sklearn") == "Scikit-learn"
    assert D.normalize("unknown thing") is None


def test_basic_extraction():
    assert skills("Experience with Python, SQL and Tableau.") == {"Python", "SQL", "Tableau"}


def test_special_characters():
    assert skills("C++ and CI/CD pipelines, plus A/B testing.") >= {"C++", "CI/CD", "A/B Testing"}


def test_no_match_inside_words():
    assert "Apache Spark" not in skills("Bring your sparkle to the team")
    assert "Excel" not in skills("We excelled last year")


def test_short_aliases_are_case_sensitive():
    assert "Machine Learning" in skills("3+ years of ML experience")
    assert "Machine Learning" not in skills("Pour 200 ml of water")
    assert "R" in skills("Python or R for analysis")
    assert "R" not in skills("Strong R&D background")


def test_longest_match_wins():
    spans = D.extract("Apache Spark experience")
    assert [s.text for s in spans] == ["Apache Spark"]


def test_taxonomy_integrity():
    """Every alias maps to exactly one skill and every prerequisite exists (catches CSV editing mistakes)."""
    import pandas as pd

    from jmi.config import CONFIG_DIR
    t = pd.read_csv(CONFIG_DIR / "skills_taxonomy.csv", dtype=str).fillna("")
    owner = {}
    for r in t.itertuples():
        for a in {r.canonical_name.lower(), *[x for x in r.aliases.split("|") if x]}:
            assert owner.setdefault(a, r.canonical_name) == r.canonical_name, f"alias {a!r} used twice"
    names = set(t["canonical_name"])
    missing = [(r.canonical_name, p) for r in t.itertuples() for p in r.prerequisites.split("|") if p and p not in names]
    assert not missing, missing
    assert t["canonical_name"].is_unique


def test_hyphen_stripped_forms_from_real_data():
    assert D.normalize("scikitlearn") == "Scikit-learn"
    assert D.normalize("problemsolving skills") == "Problem Solving"
    assert D.normalize("unix/linux") == "Linux"
