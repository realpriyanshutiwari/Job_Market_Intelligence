"""Neural skill extraction: fine-tuned JobBERT token classifier + neural normalization. No dictionary at inference.

1. The NER model reads the text and marks skill spans by context, including skills nobody listed ("Prefect").
2. Each span is mapped to a canonical taxonomy skill by meaning (nlp/normalize.py), or kept as a new skill.
3. Results carry the model's confidence: the UI pre-selects confident skills and asks the user to confirm the rest.

The regex dictionary (jmi.skills.dictionary) is only a baseline and a weak-label generator; it is not used here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jmi.config import MODELS_DIR

NER_MIN_SCORE = float(os.getenv("NER_MIN_SCORE", 0.50))
AUTO_ACCEPT_SCORE = float(os.getenv("NER_AUTO_ACCEPT", 0.80))


@dataclass
class SkillHit:
    skill: str
    mention: str
    score: float
    in_taxonomy: bool
    start: int
    end: int = -1
    source: str = "model"

    @property
    def text(self) -> str:
        return self.mention


@lru_cache(maxsize=1)
def get_ner():
    from jmi.nlp.encoder import ModelUnavailable, _overrides, set_status
    if "ner" in _overrides:
        set_status("skill NER model", "stand-in (test)")
        return _overrides["ner"]
    path = Path(os.getenv("NER_MODEL_DIR", str(MODELS_DIR / "ner-skill")))
    if not path.is_dir():
        set_status("skill NER model", f"MISSING: {path}")
        raise ModelUnavailable(f"Skill NER model not found at {path}. Train it first: "
                               "python -m jmi.nlp.weak_labels --limit 6000, then python -m jmi.nlp.ner train ... "
                               "(see docs/04_neural_nlp.md).")
    from jmi.nlp.ner import NERExtractor
    ner = NERExtractor(path)
    set_status("skill NER model", f"neural: {path.name}")
    return ner


def _valid_mention(m: str) -> bool:
    m = m.strip()
    return 2 <= len(m) <= 40 and any(c.isalpha() for c in m) and len(m.split()) <= 5


def extract_skills(text: str, ner=None, normalizer=None) -> list[SkillHit]:
    """All skills the model finds, one hit per skill (highest-confidence mention), in reading order."""
    ner = ner if ner is not None else get_ner()
    if normalizer is None:
        from jmi.nlp.normalize import get_normalizer
        normalizer = get_normalizer()
    hits: dict[str, SkillHit] = {}
    for s in ner.extract(text, normalizer=normalizer):
        if s.score < NER_MIN_SCORE or not _valid_mention(s.text):
            continue
        key = s.skill or " ".join(s.text.lower().split())
        if key not in hits or s.score > hits[key].score:
            hits[key] = SkillHit(key, s.text, round(float(s.score), 3), s.skill is not None, s.start, s.end)
    return sorted(hits.values(), key=lambda h: h.start)


def resume_skill_set(text: str) -> set[str]:
    """Skills used for scoring when there is no UI to confirm: taxonomy skills above the auto-accept confidence."""
    return {h.skill for h in extract_skills(text) if h.in_taxonomy and h.score >= AUTO_ACCEPT_SCORE}
