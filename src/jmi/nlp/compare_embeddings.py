"""Phase 5 — Compare FREE, open-source embedding models on YOUR ranking judgments.

Every candidate except
model card's licence before publishing results.

| model                                   | dim | params | notes                                                 |
|-----------------------------------------|-----|--------|-------------------------------------------------------|
| sentence-transformers/all-MiniLM-L6-v2  | 384 |  ~22M  | project default; fastest; good baseline               |
| sentence-transformers/all-mpnet-base-v2 | 768 | ~110M  | classic quality step up; ~5x slower than MiniLM       |
| BAAI/bge-small-en-v1.5                  | 384 |  ~33M  | strong retrieval for its size; query instruction added |
| gemini-embedding-2  (cloud, 4th)        | 768*| n/a    | API; skipped unless key + GEMINI_SEND_PROFILES=true   |
| intfloat/e5-small-v2                    | 384 |  ~33M  | needs "query: "/"passage: " prefixes (added for you)  |
| thenlper/gte-small                      | 384 |  ~33M  | strong small general-purpose model, no prefix         |
| google/embeddinggemma-300m              | 768 | ~308M  | Google open model; Gemma licence (gated); task prompts |

For each model: embed all job summaries, then score the ranker on your judged pairs, with
(a) semantic signal only, which isolates the embedding quality, and
(b) the full default blend, which is what users actually see.
We also record encoding time, because on a CPU a slightly better model can be 5x slower.

Usage:
  python -m jmi.nlp.compare_embeddings
  python -m jmi.nlp.compare_embeddings --models BAAI/bge-small-en-v1.5 thenlper/gte-small
  python -m jmi.nlp.compare_embeddings --judgments data/annotations/ranking_judgments.csv
Then set the winner as EMBEDDING_MODEL in .env and run `make embeddings`.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from jmi.config import ANNOTATION_DIR, REPORTS_DIR
from jmi.nlp.embeddings import Embedder, build_job_embeddings

COMPARE_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
    "gemini-embedding-2",
    "intfloat/e5-small-v2",
    "thenlper/gte-small",
    "google/embeddinggemma-300m",
]
FREE_MODELS = [m for m in COMPARE_MODELS if not m.startswith("gemini")]
GEMINI_MODELS = ["gemini-embedding-2", "gemini-embedding-001"]


def gemini_ready() -> tuple[bool, str]:
    """Check everything Gemini needs BEFORE embedding thousands of jobs, so a missing key costs nothing."""
    import importlib.util
    import os
    if importlib.util.find_spec("google.genai") is None:
        return False, "google-genai not installed (pip install google-genai)"
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return False, "GEMINI_API_KEY not set in .env"
    if os.getenv("GEMINI_SEND_PROFILES", "false").lower() not in ("1", "true", "yes"):
        return False, "GEMINI_SEND_PROFILES is not true (needed to embed the judged TEST profiles)"
    return True, ""


def backend_for(model: str) -> str:
    return "gemini" if model.startswith("gemini") else "sentence-transformers"


def compare(models: list[str], judgments: Path, k: int = 10) -> pd.DataFrame:
    from jmi.ranking.evaluate_ranking import SYSTEMS, load_profiles, score_system
    from jmi.ranking.matcher import JobMatcher

    judg = pd.read_csv(judgments).dropna(subset=["relevance"])
    judg["relevance"] = judg["relevance"].astype(int)
    profiles = [p for p in load_profiles() if p["profile_id"] in set(judg["profile_id"])]
    rows = []
    for name in models:
        print(f"\n=== {name}")
        if backend_for(name) == "gemini":
            ok, why = gemini_ready()
            if not ok:
                print(f"  skipped: {why}")
                rows.append({"model": name, "cost": "API (free tier/paid)", "error": f"skipped: {why}"})
                continue
        try:
            t0 = time.time()
            emb = Embedder(backend_for(name), name)
            load_s = time.time() - t0
            encode_s = build_job_embeddings(embedder=emb)
        except Exception as e:  # noqa: BLE001
            print(f"  skipped: {e}")
            rows.append({"model": name, "error": str(e)[:120]})
            continue
        m = JobMatcher(embedder=emb)
        api_calls = getattr(emb.model, "calls", None)
        cache: dict = {}
        sem = score_system(m, profiles, judg, SYSTEMS["semantic_only"], k, cache)
        blend = score_system(m, profiles, judg, SYSTEMS["default_combined"], k, cache)
        n_jobs = len(m.jobs)
        rows.append({"model": name, "dim": int(m.E.shape[1]),
                     f"NDCG@{k} semantic-only": sem["NDCG@k"], f"P@{k} semantic-only": sem["P@k"],
                     f"NDCG@{k} full blend": blend["NDCG@k"],
                     "encode s / 1k jobs": round(1000 * encode_s / max(n_jobs, 1), 1),
                     "load s": round(load_s, 1),
                     "cost": "API (free tier/paid)" if backend_for(name) == "gemini" else "free, local",
                     "api calls": api_calls})
    table = pd.DataFrame(rows)
    if "dim" in table:
        table["dim"] = table["dim"].astype("Int64")
    if "error" in table:
        table["error"] = table["error"].fillna("")
    silver = "SILVER" in str(judgments)
    md = ["# Embedding model comparison", "",
          f"Judgments: `{judgments}` — {len(profiles)} profiles, {len(judg)} judged pairs, K={k}. "
          "All models are free and run locally.", "",
          "> SILVER (heuristic) judgments: this only proves the comparison runs. Use your own judgments." if silver else
          "> Prefer the simplest/fastest model unless a bigger one is clearly better: with ~20 profiles, "
          "differences under ~0.02 NDCG are within noise.", "",
          table.to_markdown(index=False), ""]
    (REPORTS_DIR / "embedding_comparison.md").write_text("\n".join(md), encoding="utf-8")
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=COMPARE_MODELS)
    ap.add_argument("--judgments", type=Path, default=ANNOTATION_DIR / "ranking_judgments.csv")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    if not a.judgments.exists():
        raise SystemExit(f"{a.judgments} not found. Create judgments first (make rank-pool, then fill relevance), "
                         "or pass --judgments data/annotations/ranking_judgments_SILVER.csv for a dry run.")
    print(compare(a.models, a.judgments, a.k).to_string(index=False))
    print(f"\nReport: {REPORTS_DIR / 'embedding_comparison.md'}")


if __name__ == "__main__":
    main()
