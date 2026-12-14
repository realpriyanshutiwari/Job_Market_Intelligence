"""Phase 5 — Candidate-to-job ranking.

final_score = w_semantic * semantic_similarity        (embedding cosine, profile vs job summary)
            + w_skills   * weighted_skill_coverage    (share of the job's skill requirements the profile evidences)
            + w_role     * role_compatibility         (same/adjacent role family x seniority distance)

Why three signals and not cosine alone? Cosine rewards similar WORDING ("passionate data person"),
not demonstrated skills; skill coverage is explainable but ignores context; role compatibility stops
a junior analyst being matched to a principal ML role because the vocabulary overlaps.

Default weights are an untuned prior. Tune them with jmi.ranking.evaluate_ranking on judged pairs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from jmi.cleaning.roles import SENIORITY_ORDER
from jmi.config import PROCESSED_DIR
from jmi.db import query_df
from jmi.nlp.embeddings import Embedder

DEFAULT_WEIGHTS = {"semantic": 0.4, "skills": 0.4, "role": 0.2}
ADJACENT_ROLES = {frozenset(p) for p in [("Data Analyst", "BI Analyst"), ("Data Scientist", "ML Engineer"),
                                         ("Data Engineer", "Analytics Engineer"), ("Data Analyst", "Data Scientist"),
                                         ("Data Engineer", "ML Engineer"), ("Analytics Engineer", "BI Analyst")]}
SOFT_SKILL_WEIGHT = 0.5


@dataclass
class Candidate:
    text: str
    target_role: str | None = None
    seniority: str | None = None
    skills: set[str] = field(default_factory=set)
    country: str | None = None
    job_type: str | None = None
    shown_by_meaning: set[str] = field(default_factory=set)

    def resolve_skills(self) -> set[str]:
        if not self.skills:
            from jmi.skills.extract import resume_skill_set
            self.skills = resume_skill_set(self.text)
        return self.skills


def role_compatibility(job_role: str, job_sen: str, target_role: str | None, cand_sen: str | None) -> float:
    if not target_role:
        r = 1.0
    elif job_role == target_role:
        r = 1.0
    elif frozenset((job_role, target_role)) in ADJACENT_ROLES:
        r = 0.5
    else:
        r = 0.0
    if cand_sen and job_sen in SENIORITY_ORDER and cand_sen in SENIORITY_ORDER:
        r *= max(0.0, 1 - 0.25 * abs(SENIORITY_ORDER[job_sen] - SENIORITY_ORDER[cand_sen]))
    return r


class JobMatcher:
    """Loads all in-scope jobs once; ranking a profile is then a few vectorised numpy operations."""

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder()
        self.jobs = query_df("""
            SELECT j.job_id, j.title_raw AS title, c.name_display AS company, j.role_family, j.seniority,
                   j.country, j.job_type, j.location_raw AS location, d.text_hash, j.source_job_link AS job_link
            FROM core.jobs j LEFT JOIN core.companies c USING (company_id)
            JOIN core.job_descriptions d USING (job_id)
            WHERE j.role_family <> 'Other' AND j.has_summary ORDER BY j.job_id""")
        req = query_df("""
            SELECT DISTINCT js.job_id, s.canonical_name AS skill, s.category, coalesce(sd.pct_of_role, 0) AS pct_of_role
            FROM core.job_skills js
            JOIN core.skills s ON s.skill_id = js.skill_id AND s.in_taxonomy
            JOIN core.jobs j ON j.job_id = js.job_id
            LEFT JOIN analytics.skill_demand sd ON sd.skill_id = s.skill_id AND sd.role_family = j.role_family
            WHERE js.source IN ('linkedin_list', 'ner_model') AND j.role_family <> 'Other'""")
        self.skill_index = {s: i for i, s in enumerate(sorted(req["skill"].unique()))}
        self.skill_names = np.array(sorted(self.skill_index, key=self.skill_index.get))
        self.job_pos = {j: i for i, j in enumerate(self.jobs["job_id"])}
        req = req[req["job_id"].isin(self.job_pos)]
        w = np.maximum(req["pct_of_role"].to_numpy() / 100, 0.1)
        w = np.where(req["category"].to_numpy() == "soft_skills", w * SOFT_SKILL_WEIGHT, w)
        self.R = sparse.csr_matrix((w, (req["job_id"].map(self.job_pos), req["skill"].map(self.skill_index))),
                                   shape=(len(self.jobs), len(self.skill_index)))
        self.req_total = np.asarray(self.R.sum(axis=1)).ravel()
        name = self.embedder.name
        ids_path = PROCESSED_DIR / f"job_embeddings_{name}_ids.npy"
        if ids_path.exists():
            ids, M = np.load(ids_path), np.load(PROCESSED_DIR / f"job_embeddings_{name}.npy")
        else:
            e = query_df("SELECT job_id, vector FROM nlp.job_embeddings WHERE model_name = :m", {"m": name})
            ids, M = e["job_id"].to_numpy(), np.vstack(e["vector"].map(np.asarray))
        pos = {j: i for i, j in enumerate(ids)}
        self.E = np.zeros((len(self.jobs), M.shape[1]), dtype=np.float32)
        have = [(self.job_pos[j], pos[j]) for j in self.jobs["job_id"] if j in pos]
        if have:
            a, b = zip(*have)
            self.E[list(a)] = M[list(b)]

    def signals(self, cand: Candidate) -> pd.DataFrame:
        from jmi.nlp.semantic_evidence import get_semantic_evidence
        skills = cand.resolve_skills()
        cvec = np.zeros(len(self.skill_index), dtype=np.float32)
        sem = get_semantic_evidence()
        found = sem.find(cand.text, exclude=skills)
        cand.shown_by_meaning = {s for s, ev in found.items() if ev.strong}
        for s, ev in found.items():
            if s in self.skill_index:
                cvec[self.skill_index[s]] = 0.75 if ev.strong else 0.5
        for s in skills:
            if s in self.skill_index:
                cvec[self.skill_index[s]] = 1.0
        coverage = np.divide(self.R @ cvec, self.req_total, out=np.zeros(len(self.jobs)), where=self.req_total > 0)
        q = self.embedder.encode([cand.text], kind="query")[0]
        semantic = np.clip(self.E @ q, 0, 1)
        role = np.array([role_compatibility(r, s, cand.target_role, cand.seniority)
                         for r, s in zip(self.jobs["role_family"], self.jobs["seniority"])])
        df = self.jobs.copy()
        df["semantic"], df["skills"], df["role"] = semantic, coverage, role
        if cand.country:
            df = df[df["country"] == cand.country]
        if cand.job_type:
            df = df[df["job_type"] == cand.job_type]
        return df

    def rank(self, cand: Candidate, k: int = 20, weights: dict | None = None,
             collapse_duplicates: bool = True) -> pd.DataFrame:
        w = weights or DEFAULT_WEIGHTS
        df = self.signals(cand)
        df["score"] = w["semantic"] * df["semantic"] + w["skills"] * df["skills"] + w["role"] * df["role"]
        df = df.sort_values("score", ascending=False)
        if collapse_duplicates:
            # Same job description multiple stores par repeat ho sakti hai, isliye best posting ek hi rakhte hain.
            df["n_same_text"] = df.groupby("text_hash")["job_id"].transform("size")
            df = df.drop_duplicates("text_hash", keep="first")
        top = df.head(k).copy()
        shown = set(cand.skills) | cand.shown_by_meaning
        top["matched_skills"] = [self._explain(j, shown)[0] for j in top["job_id"]]
        top["missing_skills"] = [self._explain(j, shown)[1] for j in top["job_id"]]
        return top.reset_index(drop=True)

    def _explain(self, job_id: int, cand_skills: set[str]) -> tuple[list[str], list[str]]:
        row = self.R.getrow(self.job_pos[job_id])
        order = np.argsort(-row.data)
        req = [self.skill_names[row.indices[i]] for i in order]
        return [s for s in req if s in cand_skills], [s for s in req if s not in cand_skills]
