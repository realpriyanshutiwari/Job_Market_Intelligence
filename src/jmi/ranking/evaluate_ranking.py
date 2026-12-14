"""Phase 5 — Evaluate and tune the ranking with human relevance judgments.

Workflow (standard IR "pooling"):
1. pool   : for each candidate profile, take the top-k jobs from several systems (semantic-only,
            skills-only, combined), merge, shuffle, and write a CSV with an empty `relevance` column.
2. judge  : YOU fill relevance = 0 (not a fit), 1 (plausible), 2 (strong fit). ~20 profiles x ~30 jobs.
3. evaluate: Precision@K, Recall@K, NDCG@K per system + weight grid search with leave-one-profile-out
            cross-validation, so the reported number is not tuned on the profiles it is scored on.

Profiles: data/annotations/candidate_profiles.jsonl  {"profile_id", "text", "target_role", "seniority"}

Usage:
  python -m jmi.ranking.evaluate_ranking pool
  python -m jmi.ranking.evaluate_ranking evaluate --judgments data/annotations/ranking_judgments.csv
  python -m jmi.ranking.evaluate_ranking silver
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from jmi.config import ANNOTATION_DIR, CONFIG_DIR, REPORTS_DIR
from jmi.ranking.matcher import Candidate, JobMatcher
from jmi.ranking.metrics import ndcg_at_k, precision_at_k, recall_at_k

SYSTEMS = {
    "semantic_only": {"semantic": 1.0, "skills": 0.0, "role": 0.0},
    "skills_only": {"semantic": 0.0, "skills": 1.0, "role": 0.0},
    "default_combined": {"semantic": 0.4, "skills": 0.4, "role": 0.2},
}


def load_profiles(path: Path | None = None) -> list[dict]:
    path = path or (ANNOTATION_DIR / "candidate_profiles.jsonl")
    if not path.exists():
        path = CONFIG_DIR / "candidate_profiles.example.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def to_candidate(p: dict) -> Candidate:
    return Candidate(text=p["text"], target_role=p.get("target_role"), seniority=p.get("seniority"))


def pool(m: JobMatcher, k: int = 15) -> Path:
    rows = []
    for p in load_profiles():
        sig = m.signals(to_candidate(p))
        ids: set[int] = set()
        for w in SYSTEMS.values():
            score = w["semantic"] * sig["semantic"] + w["skills"] * sig["skills"] + w["role"] * sig["role"]
            ids |= set(sig.loc[score.nlargest(k).index, "job_id"])
        ids_l = sorted(ids)
        random.Random(p["profile_id"]).shuffle(ids_l)
        sub = m.jobs.set_index("job_id").loc[ids_l, ["title", "role_family", "seniority"]].reset_index()
        sub.insert(0, "profile_id", p["profile_id"])
        sub["relevance"] = ""
        rows.append(sub)
    out = ANNOTATION_DIR / "ranking_judgments_TODO.csv"
    pd.concat(rows).to_csv(out, index=False)
    print(f"Fill the `relevance` column (0/1/2) and save as ranking_judgments.csv -> {out}")
    return out


def silver(m: JobMatcher) -> Path:
    """Heuristic labels so the code path can be tested. NEVER report these as results."""
    pool_path = pool(m)
    df = pd.read_csv(pool_path)
    prof = {p["profile_id"]: p for p in load_profiles()}
    jobs = m.jobs.set_index("job_id")
    rel = []
    for r in df.itertuples():
        p, j = prof[r.profile_id], jobs.loc[r.job_id]
        cov = m.signals(to_candidate(p)).set_index("job_id").loc[r.job_id, "skills"]
        same = j["role_family"] == p.get("target_role")
        rel.append(2 if same and cov >= 0.6 else 1 if same or cov >= 0.6 else 0)
    df["relevance"] = rel
    out = ANNOTATION_DIR / "ranking_judgments_SILVER.csv"
    df.to_csv(out, index=False)
    return out


def score_system(m: JobMatcher, profiles: list[dict], judg: pd.DataFrame, w: dict, k: int, cache: dict) -> dict:
    res = {"P@k": [], "R@k": [], "NDCG@k": []}
    for p in profiles:
        rel = dict(judg.loc[judg["profile_id"] == p["profile_id"], ["job_id", "relevance"]].itertuples(index=False))
        if not rel:
            continue
        sig = cache.setdefault(p["profile_id"], m.signals(to_candidate(p)))
        sig = sig[sig["job_id"].isin(rel)]
        score = w["semantic"] * sig["semantic"] + w["skills"] * sig["skills"] + w["role"] * sig["role"]
        ranked = sig.loc[score.sort_values(ascending=False).index, "job_id"].tolist()
        res["P@k"].append(precision_at_k(ranked, rel, k))
        res["R@k"].append(recall_at_k(ranked, rel, k))
        res["NDCG@k"].append(ndcg_at_k(ranked, rel, k))
    return {key: round(float(np.mean(v)), 4) if v else None for key, v in res.items()}


def weight_grid(step: float = 0.1):
    vals = np.round(np.arange(0, 1 + 1e-9, step), 2)
    for a, b in itertools.product(vals, vals):
        if a + b <= 1 + 1e-9:
            yield {"semantic": float(a), "skills": float(b), "role": float(round(1 - a - b, 2))}


def evaluate(m: JobMatcher, judgments: Path, k: int = 10) -> str:
    judg = pd.read_csv(judgments).dropna(subset=["relevance"])
    judg["relevance"] = judg["relevance"].astype(int)
    profiles = [p for p in load_profiles() if p["profile_id"] in set(judg["profile_id"])]
    cache: dict = {}
    rows = [{"system": n, **score_system(m, profiles, judg, w, k, cache)} for n, w in SYSTEMS.items()]
    grid = list(weight_grid())
    held = []
    for i, p in enumerate(profiles):
        train = profiles[:i] + profiles[i + 1:]
        best = max(grid, key=lambda w: score_system(m, train, judg, w, k, cache)["NDCG@k"] or 0)
        held.append(score_system(m, [p], judg, best, k, cache)["NDCG@k"])
    best_all = max(grid, key=lambda w: score_system(m, profiles, judg, w, k, cache)["NDCG@k"] or 0)
    rows.append({"system": f"tuned {best_all} (in-sample, optimistic)", **score_system(m, profiles, judg, best_all, k, cache)})
    rows.append({"system": "tuned, leave-one-profile-out (honest)", "P@k": None, "R@k": None,
                 "NDCG@k": round(float(np.mean([h for h in held if h is not None])), 4)})
    table = pd.DataFrame(rows)
    md = ["# Ranking evaluation", "", f"Judgments: `{judgments}` — {len(profiles)} profiles, {len(judg)} judged pairs, K={k}.",
          "", "> SILVER judgments are heuristic and only prove the code works." if "SILVER" in str(judgments) else "",
          "", table.to_markdown(index=False), ""]
    (REPORTS_DIR / "ranking_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    return table.to_string(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "evaluate", "silver"])
    ap.add_argument("--judgments", type=Path, default=ANNOTATION_DIR / "ranking_judgments.csv")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    m = JobMatcher()
    if a.cmd == "pool":
        pool(m)
    elif a.cmd == "silver":
        print(evaluate(m, silver(m), a.k))
    else:
        print(evaluate(m, a.judgments, a.k))


if __name__ == "__main__":
    main()
