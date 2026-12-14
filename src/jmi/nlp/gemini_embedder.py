"""Optional cloud backend: Google Gemini embeddings (EMBEDDING_BACKEND=gemini).

Use it as a COMPARISON against the free local models, not as the default. Things to know first:
* Free tier: text embedding is free of charge, but Google's pricing page marks free-tier content as
  "used to improve our products", and there are request and token rate limits.
  Paid tier: about $0.20 per 1M tokens ($0.10 in batch mode). Check the pricing page for current numbers.
* Privacy guard: candidate profiles/resumes are NOT sent to Gemini unless GEMINI_SEND_PROFILES=true.
  Job postings are public text, so embedding them is fine.

Implementation details (from Google's embeddings docs):
* gemini-embedding-2: no `task_type`; use text prefixes instead
  (query  -> "task: search result | query: ...",  document -> "title: none | text: ...").
  IMPORTANT: given a plain list of strings it returns ONE aggregated embedding, so every text is
  wrapped in its own Content object to get one vector per text.
* gemini-embedding-001: uses task_type RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT; truncated vectors must be
  normalized by hand (we always L2-normalize anyway).
* Output size: default 3072; we use GEMINI_OUTPUT_DIM=768 (a recommended value) to keep storage 4x smaller.
* Input limit: 8,192 tokens (embedding-2) / 2,048 (001). We chunk at ~1,200 words so both are safe.

Robustness:
* Client-side throttling on requests/minute AND estimated tokens/minute (the token limit is usually the
  binding one: 40K job summaries x ~500 tokens = ~20M tokens).
* Retries with exponential backoff on 429 / 5xx.
* A SQLite cache keyed by (model, dim, prefix, text): reruns cost nothing, and an interrupted run
  (daily quota hit, laptop closed) resumes where it stopped.

Env vars: GEMINI_API_KEY (required), GEMINI_OUTPUT_DIM=768, GEMINI_RPM=60, GEMINI_TPM=25000,
          GEMINI_BATCH=20, GEMINI_SEND_PROFILES=false
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from collections import deque
from pathlib import Path

import numpy as np

from jmi.config import PROCESSED_DIR


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


class RateLimiter:
    """Sliding 60-second window over requests and (estimated) tokens."""

    def __init__(self, rpm: int, tpm: int, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep = rpm, tpm, clock, sleep
        self.events: deque[tuple[float, int]] = deque()

    def wait(self, tokens: int) -> None:
        while True:
            now = self.clock()
            while self.events and now - self.events[0][0] >= 60:
                self.events.popleft()
            used_tok = sum(t for _, t in self.events)
            if len(self.events) < self.rpm and (used_tok + tokens <= self.tpm or not self.events):
                self.events.append((now, tokens))
                return
            self.sleep(max(0.05, 60 - (now - self.events[0][0])))


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})"
            out.update({k: np.frombuffer(v, dtype=np.float32) for k, v in self.db.execute(q, part)})
        return out

    def put_many(self, items: list[tuple[str, np.ndarray]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                            [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items])
        self.db.commit()


class GeminiEmbedder:
    def __init__(self, model_name: str = "gemini-embedding-2", client=None, cache_path: Path | None = None,
                 clock=time.monotonic, sleep=time.sleep):
        from google.genai import types

        self.types = types
        if client is None:
            if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
                raise RuntimeError("Set GEMINI_API_KEY in .env (get one free at https://aistudio.google.com/apikey)")
            from google import genai
            client = genai.Client()
        self.client = client
        self.model = model_name
        self.dim = _env_int("GEMINI_OUTPUT_DIM", 768)
        self.batch = _env_int("GEMINI_BATCH", 20)
        self.limiter = RateLimiter(_env_int("GEMINI_RPM", 60), _env_int("GEMINI_TPM", 25_000), clock, sleep)
        self.sleep = sleep
        self.v2 = "embedding-2" in model_name
        self.name = f"{model_name}-{self.dim}"
        self.cache = EmbeddingCache(cache_path or PROCESSED_DIR / "gemini_embedding_cache.sqlite")
        self.send_profiles = os.getenv("GEMINI_SEND_PROFILES", "false").lower() in ("1", "true", "yes")
        self.calls = 0

    def _prefix(self, kind: str) -> str:
        if not self.v2:
            return ""
        return "task: search result | query: " if kind == "query" else "title: none | text: "

    def _config(self, kind: str):
        kw = {"output_dimensionality": self.dim}
        if not self.v2:
            kw["task_type"] = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        return self.types.EmbedContentConfig(**kw)

    def _contents(self, texts: list[str]):
        if self.v2:
            return [self.types.Content(parts=[self.types.Part(text=t)]) for t in texts]
        return texts

    def _call(self, texts: list[str], kind: str) -> list[np.ndarray]:
        tokens = sum(len(t) for t in texts) // 4 + 1
        for attempt in range(7):
            self.limiter.wait(tokens)
            try:
                self.calls += 1
                res = self.client.models.embed_content(model=self.model, contents=self._contents(texts),
                                                       config=self._config(kind))
                vecs = [np.asarray(e.values, dtype=np.float32) for e in res.embeddings]
                if len(vecs) != len(texts):
                    raise RuntimeError(f"Gemini returned {len(vecs)} vectors for {len(texts)} texts")
                return vecs
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "code", None)
                if code in (429, 500, 502, 503, 504) and attempt < 6:
                    wait = min(120, 2 ** attempt * 2)
                    print(f"  gemini {code}: retrying in {wait}s")
                    self.sleep(wait)
                    continue
                raise
        raise RuntimeError("unreachable")

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        from jmi.nlp.embeddings import chunk_words

        if kind == "query" and not self.send_profiles:
            raise PermissionError(
                "Candidate profiles are not sent to Gemini by default (free-tier content may be used by Google). "
                "Set GEMINI_SEND_PROFILES=true only for test/example profiles you are allowed to share.")
        prefix = self._prefix(kind)
        chunks, owner = [], []
        for i, t in enumerate(texts):
            for c in chunk_words(t, size=1200, overlap=100):
                chunks.append(prefix + c)
                owner.append(i)
        keys = [EmbeddingCache.key(self.model, str(self.dim), kind, c) for c in chunks]
        cached = self.cache.get_many(keys)
        todo = [i for i, k in enumerate(keys) if k not in cached]
        for b in range(0, len(todo), self.batch):
            idx = todo[b:b + self.batch]
            vecs = self._call([chunks[i] for i in idx], kind)
            self.cache.put_many([(keys[i], v) for i, v in zip(idx, vecs)])
            cached.update({keys[i]: v for i, v in zip(idx, vecs)})
        dim = len(next(iter(cached.values()))) if cached else self.dim
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for k, o in zip(keys, owner):
            v = cached[k]
            out[o] += v / max(np.linalg.norm(v), 1e-9)
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)
