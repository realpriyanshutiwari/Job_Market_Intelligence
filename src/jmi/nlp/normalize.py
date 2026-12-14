"""Neural skill normalization: map any mention to a canonical taxonomy skill by MEANING, or abstain.

Every alias and canonical name in the taxonomy is embedded once ("skill: pyspark"). A mention is embedded the same
way and mapped to its nearest neighbour if the cosine similarity is above a threshold; otherwise it is kept as a
new skill outside the taxonomy. Identical strings have similarity 1.0, so no separate exact-match rule is needed.

The threshold is chosen with `python -m jmi.nlp.evaluate_normalizer` (held-out aliases, hyphen-stripped forms,
paraphrases, non-skills). The rule baselines (exact lookup, character n-grams) live in jmi.baselines.normalization.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from jmi.skills.dictionary import SkillDictionary, load_dictionary

NEURAL_THRESHOLD = float(os.getenv("NORMALIZE_NEURAL_THRESHOLD", 0.80))


class SkillNormalizer:
    def __init__(self, encoder, dictionary: SkillDictionary | None = None, threshold: float | None = None,
                 alias_map: dict[str, str] | None = None):
        D = dictionary or load_dictionary()
        self.alias_to_skill = dict(alias_map) if alias_map is not None else dict(D.alias_to_skill)
        self.aliases = sorted(self.alias_to_skill)
        self.threshold = NEURAL_THRESHOLD if threshold is None else threshold
        self.encoder = encoder
        self.matrix = encoder.encode([f"skill: {a}" for a in self.aliases])
        self.last_score, self.last_method = 0.0, ""

    def nearest(self, surface: str) -> tuple[str, float]:
        sims = self.matrix @ self.encoder.encode([f"skill: {' '.join(surface.lower().split())}"])[0]
        i = int(np.argmax(sims))
        return self.alias_to_skill[self.aliases[i]], float(sims[i])

    def normalize(self, surface: str) -> str | None:
        skill, score = self.nearest(surface)
        self.last_score, self.last_method = score, "meaning"
        return skill if score >= self.threshold else None


@lru_cache(maxsize=1)
def get_normalizer() -> SkillNormalizer:
    from jmi.nlp.encoder import get_encoder, set_status
    n = SkillNormalizer(get_encoder())
    set_status("skill normalization", f"neural: nearest taxonomy skill by meaning (threshold {n.threshold:.2f})")
    return n
