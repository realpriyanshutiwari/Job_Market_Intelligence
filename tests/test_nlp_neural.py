"""Neural NLP components: tested offline with a deterministic fake encoder (tests/conftest.py) and a fake NER.
These tests check behaviour and wiring; real model QUALITY is measured by the evaluation commands
(make eval-normalizer, eval-titles, evaluate-nlp, calibrate-evidence) with the real models."""
import pytest

from jmi.skills.dictionary import Span


def test_job_sentences_boilerplate_is_dropped(with_fake_encoder):
    from jmi.nlp.segment import focus_text
    text = ("3+ years of experience with SQL and Python required. Build and maintain data pipelines for analytics. "
            "We offer medical, dental and vision insurance. We are an equal opportunity employer.")
    kept, share = focus_text(text)
    assert "SQL" in kept and "pipelines" in kept and "dental" not in kept and share == pytest.approx(0.5)


def test_without_models_the_app_refuses_instead_of_using_rules(no_models):
    from jmi.nlp.encoder import ModelUnavailable
    from jmi.nlp.segment import focus_text
    with pytest.raises(ModelUnavailable):
        focus_text("Experience with Python is required. We are an equal opportunity employer.")


def test_resume_sections_use_headings_then_model(with_fake_encoder, reference_resume):
    from jmi.nlp.segment import resume_sections
    secs = dict(resume_sections(reference_resume))
    assert secs["Python (Pandas, NumPy, Scikit-learn, XGBoost, statsmodels), SQL (MySQL, PostgreSQL, SQLite), JavaScript"
                .join(["Languages: ", ""])] == "skills"
    assert any(s == "projects" for s in secs.values()) and any(s == "education" for s in secs.values())


def test_bullets_duty_vs_achievement(with_fake_encoder):
    from jmi.nlp.segment import classify_bullets
    text = ("EXPERIENCE\n- Responsible for creating weekly reports for the team.\n"
            "- Reduced report preparation time by 40% by automating it in Python.\n")
    labels = {b[0][:20]: b[1] for b in classify_bullets(text)}
    assert labels["Responsible for crea"] == "duty" and labels["Reduced report prepa"] == "achievement"


def test_neural_normalizer_maps_by_embedding(fake_encoder):
    from jmi.nlp.normalize import SkillNormalizer
    n = SkillNormalizer(encoder=fake_encoder)
    assert n.normalize("PySpark") == "Apache Spark"
    assert n.normalize("bachelor's degree in arts") is None


def test_char_baseline_still_available_for_comparison():
    from jmi.baselines.normalization import CharNormalizer
    assert CharNormalizer().normalize("scikitt-learn") == "Scikit-learn"


def test_semantic_evidence_finds_unnamed_skill(fake_encoder):
    from jmi.nlp.semantic_evidence import SemanticEvidence
    se = SemanticEvidence(fake_encoder, threshold=0.35, skills=["ETL", "Computer Vision"])
    hits = se.find("Built data pipelines that extract, transform and load sales data every night.")
    assert "ETL" in hits and "Computer Vision" not in hits


class SpanNER:
    def __init__(self, spans):
        self.spans = spans

    def extract(self, text, normalizer=None):
        out = []
        for word, score in self.spans:
            i = text.find(word)
            if i >= 0:
                out.append(Span(i, i + len(word), word, normalizer.normalize(word) if normalizer else None, score))
        return out


def test_extraction_is_the_ner_model_only(fake_encoder):
    from jmi.nlp.normalize import SkillNormalizer
    from jmi.skills.extract import extract_skills
    text = "Built pipelines in Python with Zenml and pyspark. Also SQL."
    ner = SpanNER([("Python", 0.99), ("Zenml", 0.91), ("pyspark", 0.88), ("with", 0.30)])
    hits = {h.skill: h for h in extract_skills(text, ner=ner, normalizer=SkillNormalizer(encoder=fake_encoder))}
    assert hits["Python"].in_taxonomy and hits["Apache Spark"].in_taxonomy
    assert hits["zenml"].in_taxonomy is False
    assert "with" not in hits
    assert "SQL" not in hits


def test_title_classifier_trains_on_weak_labels_and_predicts(fake_encoder):
    from sklearn.linear_model import LogisticRegression

    from jmi.cleaning.roles import role_family
    from jmi.nlp.title_classifier import TitleClassifier
    titles = ["senior data engineer", "data engineer", "big data engineer", "data analyst", "business data analyst",
              "registered nurse", "nurse practitioner", "cashier", "store cashier", "junior data analyst"]
    X = fake_encoder.encode(titles)
    fam = LogisticRegression(max_iter=500).fit(X, [role_family(t) for t in titles])
    sen = LogisticRegression(max_iter=500).fit(X, ["Senior", "Mid", "Mid", "Mid", "Mid", "Mid", "Mid", "Mid", "Mid", "Junior"])
    pred = TitleClassifier(fake_encoder, fam, sen).predict(["lead data engineer", "night nurse"])
    assert list(pred["role_family"]) == ["Data Engineer", "Other"]


def test_reference_resume_education_is_not_experience(stub_resume_classifiers, reference_resume):
    from jmi.ranking.advisor import career_stage, estimate_years
    years = estimate_years(reference_resume, current_year=2026.9)
    assert years is None
    assert career_stage(reference_resume, years) == "Junior"


def test_reference_resume_skills(reference_resume):
    from jmi.skills.extract import extract_skills
    found = {h.skill for h in extract_skills(reference_resume) if h.in_taxonomy}
    assert {"Python", "SQL", "Pandas", "Scikit-learn", "Power BI", "Tableau", "Excel"} <= found
