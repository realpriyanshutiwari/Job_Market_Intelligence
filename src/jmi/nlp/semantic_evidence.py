"""Neural skill evidence: does a resume SENTENCE show a skill, even without naming it?

    "Built DAGs moving 2 TB/day from Kafka into Snowflake"  ~  "ETL / data pipelines"     -> evidence for ETL

How: every evidence sentence (lines the neural section classifier puts in experience / projects / summary /
activities; never contact lines or keyword lists) is embedded, as is a short description of every CONCEPT skill
(taxonomy kind == concept; named tools are never inferred). A skill is evidenced when its best sentence is above
a calibrated threshold, and STRONGLY evidenced when clearly above it.

Calibration (`python -m jmi.nlp.semantic_evidence calibrate`) uses rule knowledge only as weak LABELS:
* evidence threshold : job-posting sentences that mention a tool which implies a concept skill (but never name it)
                       are positives, sentences about unrelated skills negatives; lowest threshold with precision >= 0.8.
* similar-tool threshold (used by skills.inference.similar_known): known substitute pairs (Snowflake~Redshift)
                       vs. other same-category tool pairs; threshold maximizing F1.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from jmi.config import MODELS_DIR, REPORTS_DIR
from jmi.nlp.segment import split_sentences
from jmi.skills.dictionary import load_dictionary

CALIBRATION_FILE = MODELS_DIR / "semantic_evidence.json"
DEFAULT_THRESHOLD = 0.55
STRONG_MARGIN = 0.12
TARGET_PRECISION = 0.80
SIMILAR_TARGET_PRECISION = 0.60
EVIDENCE_SECTIONS = {"experience", "projects", "summary", "activities"}


def skill_query(skill: str, D=None) -> str:
    D = D or load_dictionary()
    aliases = sorted(a for a, s in D.alias_to_skill.items() if s == skill and a != skill.lower())[:6]
    return f"{skill}" + (f" ({', '.join(aliases)})" if aliases else "")


def evidence_sentences(resume_text: str, with_section: bool = False) -> list:
    """Sentences from experience/project/summary/activity lines only (decided by the neural section classifier)."""
    from jmi.nlp.segment import resume_sections
    out = [(s, sec) for line, sec in resume_sections(resume_text) if sec in EVIDENCE_SECTIONS
           for s in split_sentences(line)]
    return out if with_section else [s for s, _ in out]


class Evidence(NamedTuple):
    score: float
    sentence: str
    strong: bool


def load_calibration() -> dict:
    return json.loads(CALIBRATION_FILE.read_text()) if CALIBRATION_FILE.exists() else {}


class SemanticEvidence:
    def __init__(self, encoder, threshold: float = DEFAULT_THRESHOLD, skills: list[str] | None = None):
        from jmi.skills.inference import inferable_by_meaning
        D = load_dictionary()
        self.encoder, self.threshold = encoder, threshold
        self.skills = skills or inferable_by_meaning(D.skills)
        self.Q = encoder.encode([skill_query(s, D) for s in self.skills])

    def scores(self, sentences: list[str]) -> np.ndarray:
        if not sentences:
            return np.zeros((len(self.skills), 0), dtype=np.float32)
        return self.Q @ self.encoder.encode(sentences).T

    def is_strong(self, score: float) -> bool:
        return score >= self.threshold + STRONG_MARGIN

    def find_in_sentences(self, sents: list[str], exclude: set[str] | None = None,
                          claim_only: set[int] | None = None) -> dict[str, Evidence]:
        """claim_only: indices of sentences that are self-descriptions (summary). They can show a skill only WEAKLY:
        "experience analysing data from multiple sources" in a summary is a claim, not evidence of Data Engineering.
        STRONG evidence ("Add the keyword") needs a project / experience / activity sentence."""
        S = self.scores(sents)
        claim_only = claim_only or set()
        work = [j for j in range(len(sents)) if j not in claim_only]
        out = {}
        for i, skill in enumerate(self.skills):
            if (exclude and skill in exclude) or S.shape[1] == 0:
                continue
            j = int(S[i].argmax())
            if S[i, j] < self.threshold:
                continue
            jw = max(work, key=lambda k: S[i, k]) if work else None
            if jw is not None and self.is_strong(float(S[i, jw])):
                out[skill] = Evidence(round(float(S[i, jw]), 3), sents[jw], True)
            else:
                out[skill] = Evidence(round(float(S[i, j]), 3), sents[j], False)
        return out

    def find(self, resume_text: str, exclude: set[str] | None = None) -> dict[str, Evidence]:
        """{skill: Evidence(similarity, best sentence, strong)} for concept skills evidenced by meaning in a RESUME."""
        pairs = evidence_sentences(resume_text, with_section=True)
        return self.find_in_sentences([s for s, _ in pairs], exclude,
                                      claim_only={k for k, (_, sec) in enumerate(pairs) if sec == "summary"})


@lru_cache(maxsize=1)
def get_semantic_evidence() -> SemanticEvidence:
    from jmi.nlp.encoder import get_encoder, set_status
    enc = get_encoder()
    cal = load_calibration()
    if "threshold" in cal:
        set_status("semantic skill evidence", f"neural: threshold {cal['threshold']:.2f} (calibrated, "
                                              f"precision {cal['precision']:.2f} / recall {cal['recall']:.2f})")
        return SemanticEvidence(enc, cal["threshold"])
    set_status("semantic skill evidence", f"neural: threshold {DEFAULT_THRESHOLD} (UNCALIBRATED: run "
                                          "`python -m jmi.nlp.semantic_evidence calibrate`)")
    return SemanticEvidence(enc, DEFAULT_THRESHOLD)


def build_calibration_set(texts: list[str], max_per_rule: int = 40, seed: int = 13):
    import random

    from jmi.skills.inference import _rules, inferable_by_meaning
    D = load_dictionary()
    by_skill, _, _ = _rules()
    allowed = set(inferable_by_meaning(list(by_skill)))
    rng = random.Random(seed)
    sents = [s for t in texts for s in split_sentences(t)]
    rng.shuffle(sents)
    tagged = [(s, D.extract_skills(s)) for s in sents[:60_000]]
    pos, neg = [], []
    for target, sources in by_skill.items():
        if target not in D.category or target not in allowed:
            continue
        p = [(s, target) for s, sk in tagged if sk & set(sources) and target not in sk][:max_per_rule]
        unrelated = [(s, target) for s, sk in tagged
                     if sk and not sk & (set(sources) | {target}) and all(D.category.get(x) != D.category[target] for x in sk)]
        pos += p
        neg += rng.sample(unrelated, min(len(unrelated), len(p)))
    return pos, neg


def calibrate_similar_tools(enc) -> dict:
    """Threshold for 'quick to learn, similar to X': known substitute groups are positives (weak labels)."""
    import itertools

    from jmi.skills.inference import _rules
    D = load_dictionary()
    _, _, groups = _rules()
    tools = [s for s in D.skills if D.kind.get(s) == "tool"]
    V = dict(zip(tools, enc.encode([skill_query(s, D) for s in tools])))
    pos = {frozenset(p) for g in groups for p in itertools.combinations(sorted(g), 2) if all(x in V for x in p)}
    neg = {frozenset(p) for p in itertools.combinations(tools, 2)
           if D.category[p[0]] == D.category[p[1]] and frozenset(p) not in pos}
    sp = np.array([float(V[a] @ V[b]) for a, b in map(sorted, pos)])
    sn = np.array([float(V[a] @ V[b]) for a, b in map(sorted, neg)])
    res = {"similar_threshold": 1.01, "similar_precision": None, "similar_recall": 0.0,
           "similar_pairs": [len(sp), len(sn)], "similar_target_precision": SIMILAR_TARGET_PRECISION}
    for t in np.arange(0.30, 0.99, 0.01):
        tp, fp = int((sp >= t).sum()), int((sn >= t).sum())
        if tp >= 3 and tp / (tp + fp) >= SIMILAR_TARGET_PRECISION:
            res.update(similar_threshold=round(float(t), 2), similar_precision=round(tp / (tp + fp), 3),
                       similar_recall=round(tp / len(sp), 3))
            break
    return res


def calibrate() -> dict:
    from jmi.db import query_df
    from jmi.nlp.encoder import get_encoder
    enc = get_encoder()
    texts = query_df("SELECT coalesce(focus_text, cleaned_text) AS t FROM core.job_descriptions "
                     "ORDER BY text_hash LIMIT 4000")["t"].tolist()
    pos, neg = build_calibration_set(texts)
    se = SemanticEvidence(enc)
    idx = {s: i for i, s in enumerate(se.skills)}

    def sim(pairs):
        if not pairs:
            return np.array([])
        E = enc.encode([s for s, _ in pairs])
        return np.array([float(se.Q[idx[k]] @ e) for (_, k), e in zip(pairs, E)])
    sp, sn = sim(pos), sim(neg)
    best = {"threshold": 0.9, "precision": 1.0, "recall": 0.0}
    for t in np.arange(0.20, 0.90, 0.01):
        tp, fp = (sp >= t).sum(), (sn >= t).sum()
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / len(sp) if len(sp) else 0.0
        if prec >= TARGET_PRECISION:
            best = {"threshold": round(float(t), 2), "precision": round(float(prec), 3), "recall": round(float(rec), 3)}
            break
    best.update(n_pos=len(pos), n_neg=len(neg), target_precision=TARGET_PRECISION)
    best.update(calibrate_similar_tools(enc))
    MODELS_DIR.mkdir(exist_ok=True)
    CALIBRATION_FILE.write_text(json.dumps(best, indent=2))
    (REPORTS_DIR / "semantic_evidence_calibration.md").write_text(
        "# Neural evidence calibration\n\n"
        f"Evidence: {len(pos)} positive / {len(neg)} negative job-posting sentences. Threshold **{best['threshold']}** "
        f"(precision {best['precision']}, recall {best['recall']}; lowest threshold with precision ≥ {TARGET_PRECISION}).\n\n"
        f"Similar tools: {best['similar_pairs'][0]} known substitute pairs vs {best['similar_pairs'][1]} other same-category "
        f"pairs. Threshold **{best['similar_threshold']}** (precision {best['similar_precision']}, recall "
        f"{best['similar_recall']}; lowest threshold with precision ≥ {SIMILAR_TARGET_PRECISION}; above 1 = hint off).\n",
        encoding="utf-8")
    get_semantic_evidence.cache_clear()
    return best


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        print(calibrate())
    else:
        print(__doc__)
