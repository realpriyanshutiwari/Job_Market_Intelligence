"""Architecture guard for the project's main claim: ALL language understanding at inference is neural.

Every rule-based component (regex skill dictionary, skill-implication rules, title rules, character-similarity
normalizer) is made to RAISE, then the resume flow is run. If any product code path still calls a rule, this test
fails. Rules may only be used for weak labels, calibration and baselines (offline commands, not tested here).
"""
import pytest

from jmi.cleaning.text_rules import normalize_resume_text


@pytest.fixture
def rules_forbidden(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a RULE-BASED component was called at inference")
    from jmi.baselines import normalization
    from jmi.cleaning import roles
    from jmi.skills import dictionary, inference
    monkeypatch.setattr(dictionary.SkillDictionary, "extract", boom)
    monkeypatch.setattr(dictionary.SkillDictionary, "extract_skills", boom)
    monkeypatch.setattr(inference, "implied_skills", boom)
    monkeypatch.setattr(inference, "_rules", boom)
    for name in ("role_family", "rule_match", "seniority_from_title"):
        monkeypatch.setattr(roles, name, boom)
    monkeypatch.setattr(normalization.CharNormalizer, "normalize", boom)


def test_resume_flow_uses_no_rules(rules_forbidden, pdf_resume):
    from jmi.app.resume import redact_names
    from jmi.nlp.segment import classify_bullets, resume_sections
    from jmi.nlp.semantic_evidence import get_semantic_evidence
    from jmi.ranking.advisor import career_stage, estimate_years, resume_checks
    from jmi.skills.extract import extract_skills
    from jmi.skills.inference import similar_known
    text = redact_names(normalize_resume_text(pdf_resume))
    hits = extract_skills(text)
    have = {h.skill for h in hits if h.in_taxonomy}
    assert have
    resume_sections(text)
    classify_bullets(text)
    career_stage(text, estimate_years(text))
    resume_checks(text)
    get_semantic_evidence().find(text, exclude=have)
    similar_known("AWS", have)


try:
    from jmi.db import connect_raw
    with connect_raw() as _c:
        _c.execute("SELECT 1 FROM analytics.skill_demand LIMIT 1")
    DB_OK = True
except Exception:  # noqa: BLE001
    DB_OK = False


@pytest.mark.skipif(not DB_OK, reason="needs the database with analytics built")
def test_full_advice_uses_no_rules(rules_forbidden, pdf_resume):
    from jmi.ranking.advisor import advise
    from jmi.ranking.matcher import JobMatcher
    a = advise(normalize_resume_text(pdf_resume), JobMatcher())
    assert len(a.roles) and "## What to add to your resume" in a.to_markdown()
