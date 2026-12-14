"""Neural job-title classifier: title -> role family and seniority (sentence embeddings + logistic regression).

Training data (weak supervision, no hand labels needed):
* distinct titles from the postings CSV(s) in data/raw (the full 1.3M file, if you have it there, adds thousands of
  non-data titles), plus config/title_other_examples.txt: ~170 non-data titles incl. near-misses ("financial
  analyst", "data entry clerk") so the model learns "Other" even when only the data-role subset is loaded
* labels from the rule baseline (jmi.cleaning.roles), i.e. weak labels. The model learns from them, and
  generalizes by meaning to titles no rule covers ("Insights Manager, Data", "Quantitative Researcher - ML").

Evaluation: hand-labelled titles (config/title_labels.curated.csv + data/annotations/title_labels.csv) are NEVER used
for training; `train` reports macro-F1 of the neural model vs the rule baseline on them.

    python -m jmi.nlp.title_classifier train        -> models/title_classifier.joblib + reports/title_classifier_neural.md
"""
from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache

import joblib
import pandas as pd

from jmi.config import (
    CONFIG_DIR,
    MODELS_DIR,
    POSTINGS_FILE,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
)

MODEL_FILE = MODELS_DIR / "title_classifier.joblib"
NO_SIGNAL = "Mid"


def _title_sources() -> list:
    paths = [RAW_DATA_DIR / POSTINGS_FILE, PROJECT_ROOT / "data" / "raw" / POSTINGS_FILE]
    seen, out = set(), []
    for p in paths:
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            out.append(p)
    return out


def collect_titles(max_other_sample: int = 40_000) -> pd.DataFrame:
    """Distinct lower-cased titles; from big files, every in-scope-looking title plus a hash sample of the rest."""
    from jmi.cleaning.roles import role_family
    titles: dict[str, None] = {}
    for path in _title_sources():
        for ch in pd.read_csv(path, usecols=["job_title"], dtype="string", chunksize=200_000):
            for t in ch["job_title"].dropna().str.strip().str.lower().unique():
                if not t:
                    continue
                keep = role_family(t) != "Other" or int(hashlib.md5(t.encode()).hexdigest()[:6], 16) % 50 == 0
                if keep:
                    titles[t] = None
    extra = CONFIG_DIR / "title_other_examples.txt"
    for line in extra.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            titles[line.strip().lower()] = None
    df = pd.DataFrame({"title": list(titles)})
    other = df[df["title"].map(role_family) == "Other"]
    if len(other) > max_other_sample:
        df = pd.concat([df[df["title"].map(role_family) != "Other"], other.sample(max_other_sample, random_state=42)])
    return df.reset_index(drop=True)


class TitleClassifier:
    def __init__(self, encoder, family_clf, seniority_clf):
        self.encoder, self.family_clf, self.seniority_clf = encoder, family_clf, seniority_clf

    def predict(self, titles: list[str], batch: int = 2048) -> pd.DataFrame:
        rows = []
        for i in range(0, len(titles), batch):
            X = self.encoder.encode([t or "" for t in titles[i:i + batch]])
            pf, ps = self.family_clf.predict_proba(X), self.seniority_clf.predict_proba(X)
            for a, b in zip(pf, ps):
                rows.append((self.family_clf.classes_[a.argmax()], float(a.max()),
                             self.seniority_clf.classes_[b.argmax()], float(b.max())))
        return pd.DataFrame(rows, columns=["role_family", "role_conf", "seniority", "seniority_conf"])


@lru_cache(maxsize=1)
def get_title_classifier() -> TitleClassifier:
    from jmi.nlp.encoder import ModelUnavailable, _overrides, get_encoder, set_status
    if "titles" in _overrides:
        set_status("title classifier", "stand-in (test)")
        return _overrides["titles"]
    if not MODEL_FILE.exists():
        set_status("title classifier", "MISSING")
        raise ModelUnavailable(f"Title classifier not found at {MODEL_FILE}. Train it: python -m jmi.nlp.title_classifier train")
    m = joblib.load(MODEL_FILE)
    set_status("title classifier", f"neural: embeddings + logistic regression ({m['n_train']:,} weakly labelled titles)")
    return TitleClassifier(get_encoder(), m["family"], m["seniority"])


def train(encoder=None) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    from jmi.cleaning.evaluate_titles import load_labels
    from jmi.cleaning.roles import role_family, seniority_from_title
    from jmi.nlp.encoder import get_encoder
    enc = encoder or get_encoder()
    df = collect_titles()
    gold = load_labels()
    df = df[~df["title"].isin(set(gold["title"].str.lower()))]
    df["family"] = df["title"].map(role_family)
    df["seniority"] = df["title"].map(lambda t: seniority_from_title(t) or NO_SIGNAL)
    print(f"training on {len(df):,} weakly labelled titles:", df["family"].value_counts().to_dict())
    X = enc.encode(df["title"].tolist())
    fam = LogisticRegression(max_iter=3000, class_weight="balanced", C=4.0).fit(X, df["family"])
    sen = LogisticRegression(max_iter=3000, class_weight="balanced", C=4.0).fit(X, df["seniority"])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"family": fam, "seniority": sen, "n_train": len(df)}, MODEL_FILE)

    clf = TitleClassifier(enc, fam, sen)
    y = gold["role_family"].to_numpy()
    neural = clf.predict(gold["title"].tolist())["role_family"].to_numpy()
    rules = gold["title"].map(role_family).to_numpy()
    labels = sorted(set(y))
    res = {"n_train": len(df), "n_gold": len(gold),
           "neural_macro_f1": round(f1_score(y, neural, labels=labels, average="macro"), 4),
           "rule_baseline_macro_f1": round(f1_score(y, rules, labels=labels, average="macro"), 4)}
    errs = gold.assign(neural=neural)[neural != y][["title", "role_family", "neural"]]
    (REPORTS_DIR / "title_classifier_neural.md").write_text("\n".join([
        "# Neural title classifier", "",
        f"Trained on {len(df):,} titles with weak labels from the rule baseline; evaluated on {len(gold)} hand-labelled "
        "titles that were excluded from training.", "",
        "| System | macro-F1 on hand-labelled titles |", "|---|---|",
        f"| rule baseline (roles.yaml) | {res['rule_baseline_macro_f1']} |",
        f"| **neural (embeddings + LR)** | **{res['neural_macro_f1']}** |", "",
        "Note: the hand-labelled set was used to refine the rules earlier, so the rule score is optimistic. "
        "Add fresh labels on real titles (`make label-titles`) for an unbiased comparison.", "",
        "## Neural errors", "", errs.to_markdown(index=False) if len(errs) else "_none_", ""]), encoding="utf-8")
    get_title_classifier.cache_clear()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.parse_args()
    print(train())
