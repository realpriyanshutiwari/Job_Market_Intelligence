"""Shared test fixtures: offline STAND-INS for the neural models.

The application is neural-only and raises ModelUnavailable when a model is missing. Unit tests must run offline
and instantly, so an autouse fixture injects stand-ins through `jmi.nlp.encoder.use_models`:

* FakeEncoder  : deterministic bag-of-words "embedding" (hashed word counts): texts sharing words are similar.
* FakeNER      : finds skill mentions the way a trained NER model would report them (span + confidence). It is
                 built on the taxonomy aliases because tests need a predictable tagger, NOT because the product
                 uses a dictionary. The real JobBERT model is evaluated by jmi.nlp.evaluate.
* FakePII      : marks capitalized words from a known list as PER (like the BERT NER pipeline output).
* FakeTitles   : title stand-in with the TitleClassifier.predict interface.

Real quality is measured with the real models by the evaluation scripts, not by unit tests.
"""
import hashlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest


class FakeEncoder:
    dim = 512

    def encode(self, texts, batch_size=64):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9+#]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(n, 1e-9, None)


@dataclass
class _Span:
    text: str
    start: int
    end: int
    score: float
    skill: str | None


class FakeNER:
    """Spans with confidences; `low` mentions get a low score (to test the confirm-in-UI path)."""

    def __init__(self, extra: dict[str, float] | None = None, low: set[str] | None = None):
        from jmi.skills.dictionary import load_dictionary
        self.D, self.extra, self.low = load_dictionary(), extra or {}, {x.lower() for x in (low or set())}
        self._tag = self.D.extract

    def extract(self, text, normalizer=None):
        out = []
        for s in self._tag(text):
            surface = text[s.start:s.end]
            score = 0.6 if surface.lower() in self.low else 0.95
            out.append(_Span(surface, s.start, s.end, score, normalizer.normalize(surface) if normalizer else s.skill))
        for mention, score in self.extra.items():
            for m in re.finditer(re.escape(mention), text):
                out.append(_Span(mention, m.start(), m.end(), score,
                                 normalizer.normalize(mention) if normalizer else None))
        return out


class FakePII:
    def __init__(self, names=("Jane", "Doe", "Candidate", "Name", "Priya", "Sharma")):
        self.names = {n.lower() for n in names}

    def __call__(self, text):
        return [{"entity_group": "PER", "score": 0.99, "start": m.start(), "end": m.end()}
                for m in re.finditer(r"[A-Z][a-z]+(?: [A-Z][a-z]+)*", text)
                if all(w.lower() in self.names for w in m.group().split())]


class FakeTitles:
    def predict(self, titles):
        from jmi.cleaning.roles import role_family, seniority_from_title
        return pd.DataFrame({"role_family": [role_family(t) for t in titles], "role_conf": 0.9,
                             "seniority": [seniority_from_title(t) or "Mid" for t in titles], "seniority_conf": 0.9})


@pytest.fixture(autouse=True)
def fake_models():
    """Every test runs with offline stand-ins for all neural models."""
    from jmi.nlp.encoder import reset_models, use_models
    enc = FakeEncoder()
    use_models(encoder=enc, ner=FakeNER(), pii=FakePII(), titles=FakeTitles())
    yield enc
    reset_models()


@pytest.fixture
def fake_encoder(fake_models):
    return fake_models


@pytest.fixture
def with_fake_encoder(fake_models):
    return fake_models


@pytest.fixture
def no_models():
    """No models at all: the application must REFUSE (ModelUnavailable), never fall back to rules."""
    from jmi.nlp import encoder
    encoder.reset_models()
    orig = encoder.get_encoder

    def missing():
        raise encoder.ModelUnavailable("no encoder (test)")
    encoder.get_encoder = missing
    yield
    encoder.get_encoder = orig
    encoder.reset_models()


@pytest.fixture
def reference_resume():
    """A real fresher's resume (shared by the project owner), anonymized: name, phone and e-mail removed."""
    from pathlib import Path
    return (Path(__file__).parent / "fixtures" / "resume_fresher_ds.txt").read_text(encoding="utf-8")


@pytest.fixture
def pdf_resume():
    from pathlib import Path
    return (Path(__file__).parent / "fixtures" / "resume_pdf_extracted.txt").read_text(encoding="utf-8")


HEADINGS = {"experience": "experience", "work experience": "experience", "skills": "skills", "projects": "projects",
            "education": "education", "summary": "summary", "certifications": "certifications", "activities": "activities",
            "technical skills": "skills", "leadership": "activities"}


@pytest.fixture
def stub_resume_classifiers(monkeypatch):
    """Deterministic stand-ins for the neural section / bullet / career-stage classifiers, so tests of the code
    AROUND them (date parsing, checks, advice wording) don't depend on how a bag-of-words fake embeds a line.
    Lines follow the last heading; before any heading, 'University'/'B.Tech' lines are education, others experience."""
    from jmi.nlp import segment

    def sections(text):
        out, cur = [], None
        for line in segment._lines(text):
            key = line.strip().lower().rstrip(":")
            if key in HEADINGS:
                cur = HEADINGS[key]
                out.append((line, cur))
                continue
            if re.search(r"(?i)\[email\]|\[phone\]|linkedin|https?://|^links:", line):
                sec = "contact"
            elif cur:
                sec = cur
            else:
                sec = "education" if re.search(r"(?i)university|b\.tech|institute", line) else (
                    "contact" if line.isupper() else "experience")
            out.append((line, sec))
        return out

    def bullets(text):
        return [(l, "achievement" if re.search(r"\d", l) else "duty", 0.9) for l, s in sections(text)
                if s in ("experience", "projects", "activities") and len(l.split()) >= 5]

    def stage(text):
        return ("fresher", 0.9) if re.search(r"(?i)student|fresher|graduat", text) else ("experienced", 0.9)

    monkeypatch.setattr(segment, "resume_sections", sections)
    monkeypatch.setattr(segment, "classify_bullets", bullets)
    monkeypatch.setattr(segment, "career_stage_neural", stage)
    return sections
