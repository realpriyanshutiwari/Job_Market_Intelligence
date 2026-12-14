"""Model registry: every neural model the application uses, loaded once and REQUIRED.

The application is neural-only: there are no rule-based fallbacks at inference time. If a model is missing, the
app stops with a clear message saying how to get it (ModelUnavailable), instead of silently degrading.

Models:
  encoder       sentence-transformer shared by normalization, evidence, sentence/line classifiers, titles, ranking
                (NLP_ENCODER_MODEL, default all-MiniLM-L6-v2; downloaded automatically)
  skill NER     fine-tuned JobBERT token classifier            (NER_MODEL_DIR, default models/ner-skill; `make train-ner`)
  title model   role-family + seniority classifier on embeddings (models/title_classifier.joblib; `make train-titles`)
  name NER      pre-trained BERT NER for removing names        (PII_NER_MODEL, default dslim/bert-base-NER)

Tests (and offline development) inject stand-ins with use_models(...); production code never does.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

ENCODER_MODEL = os.getenv("NLP_ENCODER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_overrides: dict = {}
_status: dict[str, str] = {}


class ModelUnavailable(RuntimeError):
    """A required neural model could not be loaded. The message says how to fix it."""


class Encoder:
    def __init__(self, model):
        self.model = model

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())


def use_models(**models) -> None:
    """Inject stand-in models (tests/offline only): encoder=, ner=, pii=, titles=. Clears dependent caches."""
    _overrides.update(models)
    clear_caches()


def reset_models() -> None:
    _overrides.clear()
    clear_caches()


def clear_caches() -> None:
    get_encoder.cache_clear()
    from jmi.nlp import normalize, prototypes, semantic_evidence
    from jmi.skills import extract
    for f in (prototypes.classifier, normalize.get_normalizer, semantic_evidence.get_semantic_evidence, extract.get_ner):
        f.cache_clear()
    try:
        from jmi.nlp import title_classifier
        title_classifier.get_title_classifier.cache_clear()
    except ImportError:
        pass
    from jmi.app import resume
    resume.get_pii_ner.cache_clear()


@lru_cache(maxsize=1)
def get_encoder() -> Encoder:
    if "encoder" in _overrides:
        _status["sentence encoder"] = "stand-in (test)"
        return _overrides["encoder"]
    try:
        from sentence_transformers import SentenceTransformer
        enc = Encoder(SentenceTransformer(ENCODER_MODEL))
    except Exception as e:  # noqa: BLE001
        _status["sentence encoder"] = f"MISSING: {type(e).__name__}"
        raise ModelUnavailable(f"Sentence encoder '{ENCODER_MODEL}' could not be loaded ({e}). It downloads "
                               "automatically on first use: check your internet connection.") from e
    _status["sentence encoder"] = f"neural: {ENCODER_MODEL}"
    return enc


def set_status(component: str, value: str) -> None:
    _status[component] = value


def status() -> dict[str, str]:
    """Load every model and report what is in use (or what is missing and how to fix it)."""
    from jmi.app.resume import get_pii_ner
    from jmi.nlp.normalize import get_normalizer
    from jmi.nlp.semantic_evidence import get_semantic_evidence
    from jmi.nlp.title_classifier import get_title_classifier
    from jmi.skills.extract import get_ner
    for name, loader in [("sentence encoder", get_encoder), ("skill NER model", get_ner),
                         ("skill normalization", get_normalizer), ("semantic skill evidence", get_semantic_evidence),
                         ("title classifier", get_title_classifier), ("name redaction", get_pii_ner)]:
        try:
            loader()
            _status.setdefault(name, "neural")
        except ModelUnavailable as e:
            _status[name] = f"MISSING: {e}"
    return dict(_status)


if __name__ == "__main__":
    from jmi.nlp.encoder import (
        status as _status_of_package,
    )
    for k, v in _status_of_package().items():
        print(f"{'OK ' if not v.startswith('MISSING') else 'MISSING'}  {k:<26} {v}")
