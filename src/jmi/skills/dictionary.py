"""The skill TAXONOMY (config/skills_taxonomy.csv) and the RULE-BASED dictionary extractor.

Two separate roles:
* Taxonomy data (canonical names, aliases, category, kind, prerequisites, effort) is the LABEL SET every neural
  component maps onto. Used everywhere.
* The regex extractor (.extract / .extract_skills) is NOT used by the application. It is used only to
  (1) generate weak training labels for the neural NER model and (2) serve as the BASELINE in evaluations.
  tests/test_neural_only.py fails if the application calls it.

Why keep a dictionary baseline at all?
* It is fast (one compiled regex), fully explainable, and needs no training data.
* It gives the neural model something to BEAT. A neural model that can't beat this isn't worth its cost.

Matching rules:
* Longest alias wins ("machine learning engineer" style overlaps resolve to the longest span).
* Custom boundaries so "C++", "CI/CD", "A/B testing" work, but "Spark" doesn't match inside "Sparkle".
* Aliases of 1–2 characters ("ML", "BI", "R", "JS") are matched CASE-SENSITIVELY in upper case only,
  otherwise "r" / "bi" / "ml" would fire on ordinary words and units.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from jmi.config import CONFIG_DIR

LEFT = r"(?<![A-Za-z0-9_+#])"
RIGHT = r"(?![A-Za-z0-9_+#&])"


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    skill: str | None
    score: float = 1.0


class SkillDictionary:
    def __init__(self, taxonomy: pd.DataFrame):
        self.alias_to_skill: dict[str, str] = {}
        self.category: dict[str, str] = {}
        self.effort: dict[str, float] = {}
        self.prereqs: dict[str, list[str]] = {}
        self.kind: dict[str, str] = {}
        for r in taxonomy.fillna("").itertuples():
            canon = r.canonical_name
            self.category[canon] = r.category
            self.effort[canon] = float(r.effort_weeks) if r.effort_weeks != "" else 2.0
            self.prereqs[canon] = [p.strip() for p in str(r.prerequisites).split("|") if p.strip()]
            self.kind[canon] = getattr(r, "kind", "") or "concept"
            for al in {canon.lower(), *[a.strip().lower() for a in str(r.aliases).split("|") if a.strip()]}:
                self.alias_to_skill.setdefault(al, canon)
        long_aliases = sorted((a for a in self.alias_to_skill if len(a) > 2), key=len, reverse=True)
        short_aliases = sorted((a.upper() for a in self.alias_to_skill if len(a) <= 2), key=len, reverse=True)
        self._long = re.compile(LEFT + "(" + "|".join(map(re.escape, long_aliases)) + ")" + RIGHT, re.IGNORECASE)
        self._short = re.compile(LEFT + "(" + "|".join(map(re.escape, short_aliases)) + ")" + RIGHT) if short_aliases else None

    @property
    def skills(self) -> list[str]:
        return sorted(self.category)

    def normalize(self, surface: str) -> str | None:
        """Exact alias lookup (case/whitespace-insensitive)."""
        return self.alias_to_skill.get(re.sub(r"\s+", " ", surface.strip().lower()))

    def extract(self, text: str) -> list[Span]:
        found: list[Span] = []
        for rx in (self._long, self._short):
            if rx is None:
                continue
            for m in rx.finditer(text):
                found.append(Span(m.start(), m.end(), m.group(0), self.normalize(m.group(0))))
        found.sort(key=lambda s: (-(s.end - s.start), s.start))
        kept: list[Span] = []
        for s in found:
            # Longest match pehle rakhte hain, taaki overlapping aliases duplicate skill na bana dein.
            if all(s.end <= k.start or s.start >= k.end for k in kept):
                kept.append(s)
        return sorted(kept, key=lambda s: s.start)

    def extract_skills(self, text: str) -> set[str]:
        return {s.skill for s in self.extract(text) if s.skill}


@lru_cache(maxsize=1)
def load_dictionary() -> SkillDictionary:
    return SkillDictionary(pd.read_csv(CONFIG_DIR / "skills_taxonomy.csv", dtype="string"))
