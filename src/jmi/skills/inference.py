"""Skill knowledge used by the neural components.

* inferable_by_meaning : which skills may be suggested by NEURAL semantic evidence (concepts, never named tools),
                         taken from the taxonomy's `kind` column (data, not a rule).
* similar_known        : tools you know that are interchangeable with a missing one ("quick to learn"). NEURAL:
                         embedding similarity between the two skills' descriptions, within the same category,
                         above a threshold calibrated on known substitutes (python -m jmi.nlp.semantic_evidence calibrate).
* implied_skills       : RULE BASELINE ONLY (config/skill_implications.yaml). Used for calibration labels and the
                         baseline in evaluation reports, never by the application.
"""
from __future__ import annotations

import re
from functools import lru_cache

import yaml

from jmi.config import CONFIG_DIR

DEFAULT_SIMILAR_THRESHOLD = 0.55


@lru_cache(maxsize=1)
def _rules():
    cfg = yaml.safe_load((CONFIG_DIR / "skill_implications.yaml").read_text(encoding="utf-8"))
    by_skill = {k: list(v) for k, v in (cfg.get("implied_by_skills") or {}).items()}
    by_text = {k: re.compile(v) for k, v in (cfg.get("implied_by_text") or {}).items()}
    groups = [set(g) for g in (cfg.get("substitutes") or [])]
    return by_skill, by_text, groups


def implied_skills(text: str, explicit: set[str]) -> dict[str, str]:
    """RULE BASELINE ONLY: {implied_skill: reason} from config/skill_implications.yaml."""
    by_skill, by_text, _ = _rules()
    out: dict[str, str] = {}
    low = (text or "").lower()
    for skill, sources in by_skill.items():
        if skill in explicit:
            continue
        hits = [s for s in sources if s in explicit]
        if hits:
            out[skill] = f"implied by {', '.join(hits)}"
    for skill, rx in by_text.items():
        if skill not in explicit and skill not in out:
            m = rx.search(low)
            if m:
                out[skill] = f"implied by your experience as '{m.group(0)}'"
    return out


def inferable_by_meaning(skills: list[str]) -> list[str]:
    """Concepts only (taxonomy kind == 'concept'): you either used AWS or you didn't, so tools are never inferred."""
    from jmi.skills.dictionary import load_dictionary
    D = load_dictionary()
    return [s for s in skills if D.kind.get(s, "concept") == "concept"]


@lru_cache(maxsize=1)
def _skill_vectors():
    from jmi.nlp.encoder import get_encoder
    from jmi.nlp.semantic_evidence import skill_query
    from jmi.skills.dictionary import load_dictionary
    D = load_dictionary()
    names = D.skills
    return names, get_encoder().encode([skill_query(s, D) for s in names])


def skill_similarity(a: str, b: str) -> float:
    names, V = _skill_vectors()
    idx = {n: i for i, n in enumerate(names)}
    return float(V[idx[a]] @ V[idx[b]]) if a in idx and b in idx else 0.0


def similar_known(skill: str, have: set[str], threshold: float | None = None) -> list[str]:
    """NEURAL: tools you have whose description embedding is close to `skill`'s (same category, both tools)."""
    from jmi.nlp.semantic_evidence import load_calibration
    from jmi.skills.dictionary import load_dictionary
    D = load_dictionary()
    if D.kind.get(skill) != "tool":
        return []
    t = threshold if threshold is not None else load_calibration().get("similar_threshold", DEFAULT_SIMILAR_THRESHOLD)
    return sorted(h for h in have if h != skill and D.kind.get(h) == "tool" and D.category.get(h) == D.category.get(skill)
                  and skill_similarity(skill, h) >= t)
