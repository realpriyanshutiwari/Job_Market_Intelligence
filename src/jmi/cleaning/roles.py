"""RULE BASELINE for job titles: title -> (role_family, seniority). NOT used by the application at inference.

Used only (1) as WEAK LABELS to train the neural title classifier (jmi.nlp.title_classifier) and (2) as the
baseline it is compared against (jmi.cleaning.evaluate_titles). Rules live in config/roles.yaml.
"""
from __future__ import annotations

import re
from functools import lru_cache

import yaml

from jmi.config import CONFIG_DIR


@lru_cache(maxsize=1)
def _rules():
    cfg = yaml.safe_load((CONFIG_DIR / "roles.yaml").read_text(encoding="utf-8"))
    fams = [(f["name"], [re.compile(p) for p in f["patterns"]]) for f in cfg["role_families"]]
    sen = [(s["level"], [re.compile(p) for p in s["patterns"]]) for s in cfg["seniority"]]
    return fams, sen


def rule_match(title: str | None) -> str | None:
    """Family from the reviewed rules, or None when NO rule matched (explicit exclusions return 'Other')."""
    t = (title or "").lower().strip()
    for name, pats in _rules()[0]:
        if any(p.search(t) for p in pats):
            return name
    return None


def role_family(title: str | None) -> str:
    return rule_match(title) or "Other"


def seniority_from_title(title: str | None) -> str | None:
    t = (title or "").lower().strip()
    for level, pats in _rules()[1]:
        if any(p.search(t) for p in pats):
            return level
    return None


def seniority(title: str | None, job_level: str | None = None) -> str:
    from_title = seniority_from_title(title)
    if from_title:
        return from_title
    if job_level and job_level.strip().lower() == "associate":
        return "Junior"
    return "Mid"


SENIORITY_ORDER = {"Intern": 0, "Junior": 1, "Mid": 2, "Senior": 3, "Lead": 4}
