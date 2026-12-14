"""Gemini backend tests with a FAKE client (no network, no API key, no cost).
The fake reproduces the real API's tricky behaviour: gemini-embedding-2 returns ONE aggregated vector
when given a plain list of strings."""
import hashlib

import numpy as np
import pytest

pytest.importorskip("google.genai")
from google.genai import errors, types  # noqa: E402

from jmi.nlp.gemini_embedder import GeminiEmbedder, RateLimiter  # noqa: E402


def vec_for(text, dim=8):
    rng = np.random.default_rng(int(hashlib.md5(text.encode()).hexdigest()[:8], 16))
    return rng.normal(size=dim).tolist()


class _Emb:
    def __init__(self, values):
        self.values = values


class _Res:
    def __init__(self, embs):
        self.embeddings = embs


class FakeModels:
    def __init__(self, fail_first_with=None):
        self.requests = []
        self.fail = fail_first_with

    def embed_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        if self.fail is not None:
            code, self.fail = self.fail, None
            raise errors.ClientError(code, {"error": {"code": code, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        if "embedding-2" in model and contents and isinstance(contents[0], str):
            return _Res([_Emb(vec_for(" ".join(contents)))])
        texts = [c.parts[0].text if isinstance(c, types.Content) else c for c in contents]
        return _Res([_Emb(vec_for(t)) for t in texts])


class FakeClient:
    def __init__(self, **kw):
        self.models = FakeModels(**kw)


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_BATCH", "2")
    sleeps = []

    def _make(model="gemini-embedding-2", **kw):
        e = GeminiEmbedder(model, client=FakeClient(**kw), cache_path=tmp_path / f"{model}.sqlite",
                           sleep=sleeps.append)
        e.sleeps = sleeps
        return e
    return _make


def test_one_vector_per_text_for_embedding_2(make):
    e = make()
    v = e.encode(["Python and SQL", "Spark pipelines", "Tableau dashboards"])
    assert v.shape == (3, 8)
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    assert not np.allclose(v[0], v[1])
    first = e.client.models.requests[0]
    assert all(isinstance(c, types.Content) for c in first["contents"])


def test_embedding_2_uses_text_prefixes_not_task_type(make):
    e = make()
    e.encode(["job text"])
    req = e.client.models.requests[0]
    assert req["contents"][0].parts[0].text == "title: none | text: job text"
    assert req["config"].task_type is None and req["config"].output_dimensionality == 768


def test_embedding_001_uses_task_type(make, monkeypatch):
    monkeypatch.setenv("GEMINI_SEND_PROFILES", "true")
    e = make("gemini-embedding-001")
    e.encode(["my profile"], kind="query")
    req = e.client.models.requests[0]
    assert req["contents"] == ["my profile"] and req["config"].task_type == "RETRIEVAL_QUERY"


def test_profiles_not_sent_by_default(make):
    with pytest.raises(PermissionError):
        make().encode(["candidate resume text"], kind="query")


def test_cache_avoids_repeat_calls(make):
    e = make()
    a = e.encode(["Python", "SQL", "Excel"])
    n = e.calls
    b = e.encode(["Python", "SQL", "Excel"])
    assert e.calls == n and np.allclose(a, b)


def test_retries_on_429(make):
    e = make(fail_first_with=429)
    v = e.encode(["Python"])
    assert v.shape == (1, 8) and e.calls == 2 and e.sleeps == [2]


def test_non_retryable_error_is_raised(make):
    e = make(fail_first_with=400)
    with pytest.raises(errors.ClientError):
        e.encode(["Python"])


def test_rate_limiter_waits_when_token_budget_is_full():
    now = [0.0]
    slept = []
    rl = RateLimiter(rpm=100, tpm=1000, clock=lambda: now[0], sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    rl.wait(800)
    rl.wait(800)
    assert slept and slept[0] == pytest.approx(60)
