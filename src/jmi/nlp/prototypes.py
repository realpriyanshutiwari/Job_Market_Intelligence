"""Few-shot sentence classification with prototypes (nearest centroid in embedding space).

Why this technique: we have NO labeled training data for "is this sentence boilerplate?", "which resume section
is this line?" or "is this bullet an achievement?". A handful of example sentences per class (written in
config/nlp_prototypes.yaml) are embedded and averaged into one prototype per class; a new sentence gets the
class of the most similar prototype. This is the idea behind prototypical networks / SetFit-style few-shot
learning, without any fine-tuning.

Better, not chosen yet: fine-tune with SetFit (contrastive) on ~50 labeled examples per class. Needs labels;
the prototype seeds are the first step toward them (correct its mistakes -> you have labels).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import yaml

from jmi.config import CONFIG_DIR


@lru_cache(maxsize=1)
def seeds() -> dict:
    return yaml.safe_load((CONFIG_DIR / "nlp_prototypes.yaml").read_text(encoding="utf-8"))


class PrototypeClassifier:
    def __init__(self, examples: dict[str, list[str]], encoder, min_similarity: float = 0.0, fallback: str | None = None):
        self.labels = list(examples)
        self.encoder = encoder
        self.min_similarity, self.fallback = min_similarity, fallback
        cents = []
        for lab in self.labels:
            v = encoder.encode(examples[lab]).mean(axis=0)
            cents.append(v / max(np.linalg.norm(v), 1e-9))
        self.centroids = np.vstack(cents)

    def scores(self, texts: list[str]) -> np.ndarray:
        """(n_texts, n_labels) cosine similarity to each class prototype."""
        return self.encoder.encode(texts) @ self.centroids.T if texts else np.zeros((0, len(self.labels)))

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        sims = self.encoder.encode(texts) @ self.centroids.T
        out = []
        for row in sims:
            i = int(row.argmax())
            lab = self.labels[i] if row[i] >= self.min_similarity or self.fallback is None else self.fallback
            out.append((lab, float(row[i])))
        return out


@lru_cache(maxsize=8)
def classifier(task: str) -> PrototypeClassifier:
    """task: 'job_sentence' | 'resume_section' | 'bullet' | 'career_stage' | 'role_title'. Needs the encoder."""
    from jmi.nlp.encoder import get_encoder
    enc = get_encoder()
    cfg = seeds()[task]
    return PrototypeClassifier(cfg["classes"], enc, cfg.get("min_similarity", 0.0), cfg.get("fallback"))
