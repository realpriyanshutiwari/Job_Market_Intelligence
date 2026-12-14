"""Regressions found by running the app on a REAL resume, exactly as PDF extraction returned it
(tests/fixtures/resume_pdf_extracted.txt, anonymized). Each test names the bug it guards against."""

from jmi.cleaning.text_rules import normalize_resume_text


def test_structure_is_kept_not_flattened(pdf_resume):
    """Bug: the app flattened the resume to ONE line, so every heading vanished ('Projects section missing')."""
    t = normalize_resume_text(pdf_resume)
    lines = t.split("\n")
    assert "Projects" in lines and "Technical Skills" in lines and "Education" in lines
    assert len(lines) > 25


def test_pdf_line_wraps_and_hyphen_breaks_are_repaired(pdf_resume):
    t = normalize_resume_text(pdf_resume)
    assert "recommendations for non-technical" in t and "cross-selling strategies" in t
    assert "decision-makers" in t
    assert "\nPivot Tables" not in t and "\ngies" not in t
    assert any(l.startswith("• Compared four classification models") and l.endswith("(ROC-AUC 0.73).") for l in t.split("\n"))


def test_section_checks_on_real_layout(stub_resume_classifiers, pdf_resume):
    from jmi.ranking.advisor import resume_checks
    checks = {c["check"] for c in resume_checks(normalize_resume_text(pdf_resume))}
    assert "Projects or experience" not in checks and "Dedicated Skills section" not in checks
    assert "Links point to placeholders" in checks


def test_fresher_level_on_real_layout(stub_resume_classifiers, pdf_resume):
    from jmi.ranking.advisor import career_stage, estimate_years
    t = normalize_resume_text(pdf_resume)
    y = estimate_years(t, current_year=2026.9)
    assert y is None and career_stage(t, y) == "Junior"


def test_named_tools_are_never_inferred_by_meaning(stub_resume_classifiers, fake_encoder, pdf_resume):
    """Bug: 'Built an admin dashboard ... role-based access' was suggested as AWS evidence, a SQLite project as Spark."""
    from jmi.nlp.semantic_evidence import SemanticEvidence, evidence_sentences
    se = SemanticEvidence(fake_encoder, threshold=0.0)
    assert not {"AWS", "Apache Spark", "BigQuery", "Databricks", "dbt", "Snowflake", "Python"} & set(se.skills)
    assert {"Data Management", "Data Warehousing", "ETL", "Cloud Computing"} <= set(se.skills)
    sents = evidence_sentences(normalize_resume_text(pdf_resume))
    assert not any("[email]" in s or "LinkedIn" in s or "https://" in s for s in sents)


def test_all_caps_name_is_redacted():
    """Bug: case-sensitive NER missed ALL-CAPS header names; we retry on a Title-Cased copy of the head."""
    from jmi.app.resume import redact_names

    def cased_ner(text):
        i = text.find("Candidate Name")
        return [{"entity_group": "PER", "score": 0.99, "start": i, "end": i + 14}] if i >= 0 else []
    out = redact_names("CANDIDATE NAME\nData analyst. Worked with Candidate Name before.", ner=cased_ner)
    assert out.startswith("[name]\n") and "Candidate Name" not in out


def test_header_name_is_redacted_by_the_model_on_the_real_layout(pdf_resume):
    from jmi.app.resume import redact_names
    out = redact_names(normalize_resume_text(pdf_resume))
    assert out.startswith("[name]\n") and "CANDIDATE NAME" not in out


def test_keyword_lists_are_not_evidence(stub_resume_classifiers, pdf_resume):
    """Only lines the section classifier puts in experience/projects/summary/activities are evidence."""
    from jmi.nlp.semantic_evidence import evidence_sentences
    t = normalize_resume_text(pdf_resume)
    sents = evidence_sentences(t)
    skill_lines = [l for l, sec in stub_resume_classifiers(t) if sec in ("skills", "contact")]
    assert skill_lines and not any(s in l for s in sents for l in skill_lines)
    assert not any(s.startswith(("Excel & Data Processing:", "Tools:")) for s in sents)
    assert any(s.startswith("Designed a relational database") for s in sents)


def test_role_labels_are_relative_not_all_strong():
    import jmi.ranking.advisor as A
    from jmi.ranking.advisor import RoleFit
    fits = [RoleFit(r, 0, f, 0, "", 0) for r, f in
            [("Data Analyst", .86), ("BI Analyst", .86), ("Data Scientist", .66), ("Analytics Engineer", .70),
             ("Data Engineer", .55), ("ML Engineer", .44)]]
    best = max(f.skill_fit for f in fits)
    labels = {f.role: ("Strong fit" if f.skill_fit >= max(A.STRONG_FIT, .85 * best) else
                       "Possible fit" if f.skill_fit >= max(A.POSSIBLE_FIT, .60 * best) else "Stretch") for f in fits}
    assert labels == {"Data Analyst": "Strong fit", "BI Analyst": "Strong fit", "Data Scientist": "Possible fit",
                      "Analytics Engineer": "Possible fit", "Data Engineer": "Possible fit", "ML Engineer": "Stretch"}


def test_partial_word_name_spans_are_widened():
    """Bug: 'P[name]': the model tagged the name from its 2nd sub-word token; the span must cover the whole word."""
    from jmi.app.resume import redact_names

    def subword_ner(text):
        i = text.find("ANE DOE")
        return [{"entity_group": "PER", "score": 0.95, "start": i, "end": i + 7}] if i >= 0 else []
    assert redact_names("JANE DOE\nAnalyst", ner=subword_ner) == "[name]\nAnalyst"


def test_profile_handles_are_hidden_but_placeholders_kept():
    from jmi.app.resume import redact_contacts
    out = redact_contacts("Links: https://www.linkedin.com/in/jane-doe-123 https://github.com/janedoe github.com/YOUR-USERNAME")
    assert "jane" not in out.lower() and "linkedin.com/in/[handle]" in out and "github.com/[handle]" in out
    assert "github.com/YOUR-USERNAME" in out


def test_summary_sentences_give_only_weak_evidence(fake_encoder):
    """Bug: 'experience collecting and analysing data from multiple sources' (a summary claim) produced
    'Add the keyword: Data Engineering'. Strong evidence must come from project/experience sentences."""
    from jmi.nlp.semantic_evidence import SemanticEvidence
    se = SemanticEvidence(fake_encoder, threshold=0.0, skills=["ETL"])
    sents = ["ETL ETL ETL pipelines", "built a small website"]
    assert se.find_in_sentences(sents, claim_only={0})["ETL"].strong is False
    assert se.find_in_sentences(sents)["ETL"].strong is True
