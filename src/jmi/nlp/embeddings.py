"""Phase 4 — Dense text embeddings for jobs and candidate profiles.

Backends (set EMBEDDING_BACKEND in .env):
* "sentence-transformers" (default, the real one): all-MiniLM-L6-v2, 384-dim, fast on CPU.
  Long summaries are split into ~150-word chunks, each chunk embedded, then mean-pooled,
  because the model silently truncates at 256 word-pieces. English averages ~1.3 word-pieces per word,
  so 150 words (~200 pieces) fits with margin; 200 words would still get cut.
* Some retrieval models expect an instruction prefix (E5: "query: " / "passage: ", BGE: an
  instruction on the query side). We add the right one automatically from the model name, or you can
  override with EMBEDDING_QUERY_PREFIX / EMBEDDING_PASSAGE_PREFIX. Candidate profiles are "queries",
  job summaries are "passages".
* "gemini": Google Gemini embeddings via API (optional cloud comparison; see gemini_embedder.py for the
  free-tier data-use caveat, rate limits and the privacy guard on candidate profiles).
* "tfidf": TF-IDF + truncated SVD (a.k.a. LSA). Offline fallback for tests/CI; NOT semantic in the
  neural sense. Fitted on the job corpus and saved so candidate text is projected into the same space.

Usage:  python -m jmi.nlp.embeddings
"""
from __future__ import annotations

import argparse
import os

import joblib
import numpy as np

from jmi.config import EMBEDDING_BACKEND, EMBEDDING_MODEL, MODELS_DIR, PROCESSED_DIR


def default_prefixes(model_name: str) -> tuple[str, str]:
    """(query_prefix, passage_prefix) recommended by the model's own documentation."""
    n = model_name.lower()
    if "embeddinggemma" in n:
        return "task: search result | query: ", "title: none | text: "
    if "e5" in n:
        return "query: ", "passage: "
    if "bge" in n and "-en" in n:
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""


def chunk_words(text: str, size: int = 150, overlap: int = 30) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


class Embedder:
    def __init__(self, backend: str = EMBEDDING_BACKEND, model_name: str = EMBEDDING_MODEL):
        self.backend = backend
        if backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.name = model_name.split("/")[-1]
            q, p = default_prefixes(model_name)
            self.query_prefix = os.getenv("EMBEDDING_QUERY_PREFIX", q)
            self.passage_prefix = os.getenv("EMBEDDING_PASSAGE_PREFIX", p)
        elif backend == "gemini":
            from jmi.nlp.gemini_embedder import GeminiEmbedder
            if not model_name.startswith("gemini"):
                model_name = "gemini-embedding-2"
            self.model = GeminiEmbedder(model_name)
            self.name = self.model.name
            self.query_prefix = self.passage_prefix = ""
        elif backend == "tfidf":
            self.path = MODELS_DIR / "tfidf_lsa.joblib"
            self.model = joblib.load(self.path) if self.path.exists() else None
            self.name = "tfidf-lsa-256"
            self.query_prefix = self.passage_prefix = ""
        else:
            raise ValueError(f"Unknown EMBEDDING_BACKEND {backend!r}")

    def fit(self, corpus: list[str]) -> None:
        """Only needed for the tfidf backend."""
        if self.backend != "tfidf":
            return
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        dim = min(256, max(2, len(corpus) - 1))
        self.model = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=50_000),
                                   TruncatedSVD(n_components=dim, random_state=42))
        self.model.fit(corpus)
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(self.model, self.path)

    def encode(self, texts: list[str], batch_size: int = 64, kind: str = "passage") -> np.ndarray:
        """kind="query" for candidate profiles, "passage" for job summaries."""
        if self.backend == "gemini":
            return self.model.encode(texts, kind=kind)
        if self.backend == "tfidf":
            if self.model is None:
                raise RuntimeError("tfidf embedder not fitted; run `python -m jmi.nlp.embeddings` first")
            v = self.model.transform(texts)
        else:
            chunks, owner = [], []
            for i, t in enumerate(texts):
                prefix = self.query_prefix if kind == "query" else self.passage_prefix
                for c in chunk_words(t):
                    chunks.append(prefix + c)
                    owner.append(i)
            cv = self.model.encode(chunks, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
            v = np.zeros((len(texts), cv.shape[1]), dtype=np.float32)
            np.add.at(v, np.array(owner), cv)
        v = np.asarray(v, dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)


def build_job_embeddings(batch: int = 512, embedder: "Embedder | None" = None) -> float:
    """Embed all in-scope job summaries. Returns seconds spent encoding (for model comparisons)."""
    import time

    from jmi.db import connect_raw, query_df

    df = query_df("""SELECT d.job_id, coalesce(d.focus_text, d.cleaned_text) AS cleaned_text FROM core.job_descriptions d
                     JOIN core.jobs j ON j.job_id = d.job_id WHERE j.role_family <> 'Other' ORDER BY d.job_id""")
    emb = embedder or Embedder()
    t0 = time.time()
    if emb.backend == "tfidf":
        emb.fit(df["cleaned_text"].tolist())
    vectors = []
    with connect_raw() as conn:
        conn.execute("DELETE FROM nlp.job_embeddings WHERE model_name = %s", (emb.name,))
        with conn.cursor() as cur, cur.copy("COPY nlp.job_embeddings (job_id, model_name, dim, vector) FROM STDIN") as cp:
            for i in range(0, len(df), batch):
                part = df.iloc[i:i + batch]
                v = emb.encode(part["cleaned_text"].tolist())
                vectors.append(v)
                for jid, vec in zip(part["job_id"], v):
                    cp.write_row((int(jid), emb.name, len(vec), [float(x) for x in vec]))
                print(f"  embedded {min(i + batch, len(df)):,}/{len(df):,}", end="\r")
        conn.execute("INSERT INTO nlp.model_runs (task, model_name, model_version, params) VALUES "
                     "('embedding', %s, %s, %s)", (emb.name, emb.backend, '{"chunk_words": 150, "overlap": 30}'))
        conn.commit()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PROCESSED_DIR / f"job_embeddings_{emb.name}.npy", np.vstack(vectors))
    np.save(PROCESSED_DIR / f"job_embeddings_{emb.name}_ids.npy", df["job_id"].to_numpy())
    elapsed = time.time() - t0
    print(f"\nStored {len(df):,} vectors ({emb.name}) in {elapsed:.0f}s")
    return elapsed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="override EMBEDDING_MODEL, e.g. BAAI/bge-small-en-v1.5")
    ap.add_argument("--backend", default=EMBEDDING_BACKEND)
    a = ap.parse_args()
    build_job_embeddings(embedder=Embedder(a.backend, a.model or EMBEDDING_MODEL))
