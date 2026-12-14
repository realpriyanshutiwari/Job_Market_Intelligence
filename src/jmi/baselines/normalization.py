"""RULE BASELINE for skill normalization: exact alias lookup, then character n-gram (spelling) similarity.
Compared against the neural normalizer in `python -m jmi.nlp.evaluate_normalizer`. Not used by the application."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from jmi.skills.dictionary import load_dictionary


class CharNormalizer:
    def __init__(self, threshold: float = 0.80, alias_map: dict[str, str] | None = None, exact_only: bool = False):
        self.alias_to_skill = dict(alias_map) if alias_map is not None else dict(load_dictionary().alias_to_skill)
        self.aliases = sorted(self.alias_to_skill)
        self.threshold, self.exact_only = threshold, exact_only
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix = self.vec.fit_transform(self.aliases)

    def normalize(self, surface: str) -> str | None:
        key = " ".join(surface.strip().lower().split())
        if key in self.alias_to_skill:
            return self.alias_to_skill[key]
        if self.exact_only:
            return None
        sims = (self.matrix @ self.vec.transform([key]).T).toarray().ravel()
        i = int(np.argmax(sims))
        return self.alias_to_skill[self.aliases[i]] if sims[i] >= self.threshold else None
