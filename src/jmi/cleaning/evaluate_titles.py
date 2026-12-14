"""Phase 1/4 — Evaluate the title -> role-family classifier (the blueprint's "job/role classification").

Two systems on the same labeled titles:
* rules       : config/roles.yaml (what the pipeline uses)
* char-ngram LR: TF-IDF on character n-grams + logistic regression, scored with stratified 5-fold CV
                 (a learned baseline: if it clearly beats the rules, the rules are missing patterns)

Metrics: macro-F1 (every role counts equally, so small roles like Analytics Engineer aren't drowned out
by big ones), per-class precision/recall, confusion matrix, and the list of misclassified titles.

Labels:
* config/title_labels.curated.csv — ~120 titles written and labeled by hand as a starting test set,
  including hard cases ("Business Analyst" -> Other, "Software Engineer - Machine Learning" -> ML Engineer).
* data/annotations/title_labels.csv — YOUR labels on real titles (create with `export`). Used if present.

Usage:
  python -m jmi.cleaning.evaluate_titles export --n 300
  python -m jmi.cleaning.evaluate_titles evaluate
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from jmi.cleaning.roles import role_family
from jmi.config import ANNOTATION_DIR, CONFIG_DIR, REPORTS_DIR

ORDER = ["Data Analyst", "BI Analyst", "Data Scientist", "ML Engineer", "Data Engineer", "Analytics Engineer", "Other"]


def load_labels() -> pd.DataFrame:
    frames = [pd.read_csv(CONFIG_DIR / "title_labels.curated.csv").assign(source="curated")]
    mine = ANNOTATION_DIR / "title_labels.csv"
    if mine.exists():
        df = pd.read_csv(mine).dropna(subset=["role_family"])
        frames.append(df[["title", "role_family"]].assign(source="your_labels"))
    return pd.concat(frames, ignore_index=True).drop_duplicates("title")


def export(n: int) -> None:
    """Sample distinct real titles, stratified by the rules' prediction, plus 'Other' titles that look
    data-related (the most likely misses)."""
    from jmi.db import query_df
    df = query_df("SELECT title_clean AS title, role_family AS predicted FROM core.title_map")
    risky = df[(df["predicted"] == "Other") & df["title"].str.contains(r"data|analyt|machine|ml\b|ai\b|bi\b|scien", regex=True)]
    per = max(1, n // (len(ORDER) + 1))
    parts = [g.sample(min(len(g), per), random_state=42) for _, g in df.groupby("predicted")]
    parts.append(risky.sample(min(len(risky), per), random_state=42))
    out = pd.concat(parts).drop_duplicates("title")
    out["role_family"] = ""
    path = ANNOTATION_DIR / "title_labels_TODO.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} titles -> {path}\nFill role_family with one of {ORDER}, save as title_labels.csv")


def neural_systems(df: pd.DataFrame, encoder, folds: int) -> dict[str, np.ndarray]:
    """Neural title classifiers on the same labels:
    * zero-shot  : title embedding vs. role descriptions (config/nlp_prototypes.yaml), no training labels at all
    * weakly supervised : what the pipeline uses (models/title_classifier.joblib: embeddings + LR trained on
                          rule-labelled titles; these hand-labelled titles were excluded from its training)
    * embed + LR : sentence embeddings as features for logistic regression, cross-validated (needs labels)"""
    from jmi.nlp.prototypes import PrototypeClassifier, seeds
    cfg = seeds()["role_title"]
    zs = PrototypeClassifier(cfg["classes"], encoder, cfg.get("min_similarity", 0.0), cfg.get("fallback"))
    titles = df["title"].tolist()
    X = encoder.encode(titles)
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)
    out = {"neural zero-shot (no labels)": np.array([p for p, _ in zs.predict(titles)])}
    from jmi.nlp.title_classifier import MODEL_FILE, get_title_classifier
    if MODEL_FILE.exists():
        out["neural weakly supervised (pipeline)"] = get_title_classifier().predict(titles)["role_family"].to_numpy()
    return {
        **out,
        f"neural embeddings + LR ({folds}-fold CV)": cross_val_predict(
            lr, X, df["role_family"].to_numpy(), cv=StratifiedKFold(folds, shuffle=True, random_state=42)),
    }


def evaluate(encoder=None) -> str:
    df = load_labels()
    y = df["role_family"].to_numpy()
    rules = df["title"].map(role_family).to_numpy()

    min_class = df["role_family"].value_counts().min()
    folds = max(2, min(5, int(min_class)))
    lr = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True),
                       LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0))
    learned = cross_val_predict(lr, df["title"], y, cv=StratifiedKFold(folds, shuffle=True, random_state=42))

    labels = [c for c in ORDER if c in set(y)]
    systems = {"rules (roles.yaml)": rules, f"char-ngram LR ({folds}-fold CV)": learned}
    if encoder is None:
        from jmi.nlp.encoder import get_encoder
        encoder = get_encoder()
    if encoder is not None:
        systems.update(neural_systems(df, encoder, folds))
    rows = []
    for name, pred in systems.items():
        rows.append({"system": name, "macro_f1": round(f1_score(y, pred, labels=labels, average="macro"), 4),
                     "accuracy": round(float(np.mean(y == pred)), 4)})
    summary = pd.DataFrame(rows)
    report = pd.DataFrame(classification_report(y, rules, labels=labels, output_dict=True, zero_division=0)).T
    cm = pd.DataFrame(confusion_matrix(y, rules, labels=labels), index=[f"true: {l}" for l in labels],
                      columns=[f"pred: {l}" for l in labels])
    errors = df.assign(predicted=rules)[rules != y][["title", "role_family", "predicted", "source"]]

    md = ["# Title → role-family classifier evaluation", "",
          f"{len(df)} labeled titles ({', '.join(f'{k}: {v}' for k, v in df['source'].value_counts().items())}).", "",
          "> **Read before quoting.** The curated set was used to FIX the rules (first run: rules macro-F1 0.889, "
          "16 errors; LR 0.804). It is now a development set, so a perfect rules score on it is expected and proves "
          "little. The honest number comes from fresh labels on REAL titles (`export` command), evaluated "
          "without further rule changes.", "",
          "## Summary", "", summary.to_markdown(index=False), "",
          "## Rules: per-class metrics", "", report.round(3).to_markdown(), "",
          "## Rules: confusion matrix", "", cm.to_markdown(), "",
          "## Rules: misclassified titles (fix these in config/roles.yaml, then re-run)", "",
          errors.to_markdown(index=False) if len(errors) else "_none_", ""]
    (REPORTS_DIR / "title_classifier_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    return summary.to_string(index=False) + "\n\nMisclassified by rules:\n" + errors.to_string(index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--n", type=int, default=300)
    sub.add_parser("evaluate")
    a = ap.parse_args()
    export(a.n) if a.cmd == "export" else print(evaluate())
