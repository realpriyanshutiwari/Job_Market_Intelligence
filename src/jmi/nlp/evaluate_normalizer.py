"""Evaluate skill normalization tiers honestly: hide some known aliases, then ask each method to map them back.

Test cases (built automatically from config/skills_taxonomy.csv, so no manual labels are needed):
* held-out aliases      : each skill with 2+ aliases loses one; can we still map it?          ("powerbi" -> Power BI)
* hyphen-stripped forms : the real job_skills.csv strips hyphens                             ("scikitlearn")
* paraphrases           : hand-written synonyms that share few characters with any alias    ("neural nets")
* negatives             : non-skills that must map to NOTHING                               ("bachelor's degree")

Metrics: accuracy on positives, abstention rate, and false-mapping rate on negatives, per method.
Usage:  python -m jmi.nlp.evaluate_normalizer
"""
from __future__ import annotations

import random

import pandas as pd

from jmi.baselines.normalization import CharNormalizer
from jmi.config import CONFIG_DIR, REPORTS_DIR
from jmi.nlp.normalize import SkillNormalizer

PARAPHRASES = {
    "neural nets": "Deep Learning", "neural network models": "Deep Learning", "gradient boosted trees": "Machine Learning",
    "data viz": "Data Visualization", "building dashboards": "Data Visualization", "relational database design": "Data Modeling",
    "workflow scheduling with airflow": "Apache Airflow", "cloud data warehouse": "Data Warehousing",
    "container orchestration": "Kubernetes", "text analytics": "NLP", "image recognition": "Computer Vision",
    "experiment design": "A/B Testing", "predictive analytics": "Predictive Modeling", "microsoft excel spreadsheets": "Excel",
    "version control with git": "Git", "stakeholder communication": "Communication", "big data processing": "Big Data",
}
NEGATIVES = ["bachelor's degree", "healthcare", "customer service", "driver's license", "travel", "flexibility",
             "fast-paced environment", "remote work", "full time", "benefits", "high school diploma", "finance"]


def build_cases(seed: int = 7):
    tax = pd.read_csv(CONFIG_DIR / "skills_taxonomy.csv", dtype=str).fillna("")
    rng = random.Random(seed)
    alias_map, held = {}, []
    for r in tax.itertuples():
        aliases = sorted({r.canonical_name.lower(), *[a for a in r.aliases.split("|") if a]})
        if len(aliases) >= 3:
            out = rng.choice([a for a in aliases if a != r.canonical_name.lower()])
            held.append((out, r.canonical_name))
            aliases.remove(out)
        for a in aliases:
            alias_map[a] = r.canonical_name
    hyphen = [(a.replace("-", ""), s) for a, s in alias_map.items() if "-" in a] + \
             [(s.lower().replace("-", ""), s) for s in tax["canonical_name"] if "-" in s]
    hyphen = [(a, s) for a, s in hyphen if a not in alias_map]
    return alias_map, {"held-out alias": held, "hyphen stripped": hyphen,
                       "paraphrase": list(PARAPHRASES.items())}, NEGATIVES


def run(encoder=None) -> pd.DataFrame:
    alias_map, positives, negatives = build_cases()
    methods = {"baseline: exact lookup": CharNormalizer(alias_map=alias_map, exact_only=True),
               "baseline: exact + spelling (char n-grams)": CharNormalizer(alias_map=alias_map)}
    if encoder is not None:
        for t in (0.70, 0.75, 0.80, 0.85, 0.90):
            methods[f"neural (meaning) @ {t:.2f}"] = SkillNormalizer(encoder, alias_map=alias_map, threshold=t)
    rows = []
    for name, n in methods.items():
        for kind, cases in positives.items():
            preds = [n.normalize(s) for s, _ in cases]
            rows.append({"method": name, "case": kind, "n": len(cases),
                         "correct": round(sum(p == t for p, (_, t) in zip(preds, cases)) / max(len(cases), 1), 3),
                         "abstained": round(sum(p is None for p in preds) / max(len(cases), 1), 3),
                         "wrong": round(sum(p is not None and p != t for p, (_, t) in zip(preds, cases)) / max(len(cases), 1), 3)})
        neg = [n.normalize(s) for s in negatives]
        rows.append({"method": name, "case": "non-skill (should abstain)", "n": len(negatives),
                     "correct": round(sum(p is None for p in neg) / len(neg), 3), "abstained": round(sum(p is None for p in neg) / len(neg), 3),
                     "wrong": round(sum(p is not None for p in neg) / len(neg), 3)})
    return pd.DataFrame(rows)


def main() -> None:
    from jmi.nlp.encoder import get_encoder
    df = run(get_encoder())
    md = ["# Skill normalization evaluation", "",
          "Built from the taxonomy: held-out aliases, hyphen-stripped forms (as in the real skills file), "
          "hand-written paraphrases, and non-skills that must map to nothing.", "",
          df.to_markdown(index=False), ""]
    (REPORTS_DIR / "normalization_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
