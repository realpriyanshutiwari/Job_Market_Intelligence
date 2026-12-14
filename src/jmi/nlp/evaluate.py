"""Phase 4 — Evaluate skill extractors against HAND-ANNOTATED gold data.

Three views of quality, because each answers a different question:
* exact span   : did we find exactly the right characters?           (strict; what NER papers report)
* overlap span : did we find the mention, even if borders differ?    ("Apache Spark" vs "Spark")
* skill level  : per document, did we get the right SET of canonical skills?  (what the product needs)

Gold format (JSONL): {"text": ..., "spans": [{"start": int, "end": int, "skill": "Python"}, ...]}

Usage:
  python -m jmi.nlp.evaluate --gold data/annotations/gold.jsonl --ner models/ner-skill
  python -m jmi.nlp.evaluate --gold data/annotations/synthetic_gold.jsonl --ner models/ner-tiny
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from jmi.config import REPORTS_DIR
from jmi.nlp.ner import read_jsonl
from jmi.nlp.normalize import SkillNormalizer
from jmi.skills.dictionary import load_dictionary


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate(gold: list[dict], predict, normalizer: SkillNormalizer) -> tuple[dict, Counter, Counter]:
    ex = Counter(); ov = Counter(); sk = Counter()
    missed: Counter = Counter(); spurious: Counter = Counter()
    for doc in gold:
        g = [(s["start"], s["end"]) for s in doc["spans"]]
        preds = predict(doc["text"])
        p = [(s.start, s.end) for s in preds]
        gs, ps = set(g), set(p)
        ex["tp"] += len(gs & ps); ex["fp"] += len(ps - gs); ex["fn"] += len(gs - ps)
        ov["tp_p"] += sum(any(a < d and c < b for c, d in g) for a, b in p)
        ov["n_p"] += len(p)
        ov["tp_g"] += sum(any(a < d and c < b for c, d in p) for a, b in g)
        ov["n_g"] += len(g)
        gold_sk = {normalizer.normalize(s.get("skill") or doc["text"][s["start"]:s["end"]])
                   or (s.get("skill") or "").lower() for s in doc["spans"]}
        pred_sk = {s.skill or s.text.lower() for s in preds}
        sk["tp"] += len(gold_sk & pred_sk); sk["fp"] += len(pred_sk - gold_sk); sk["fn"] += len(gold_sk - pred_sk)
        missed.update(gold_sk - pred_sk); spurious.update(pred_sk - gold_sk)
    op = ov["tp_p"] / ov["n_p"] if ov["n_p"] else 0.0
    orr = ov["tp_g"] / ov["n_g"] if ov["n_g"] else 0.0
    res = {"exact_span": prf(ex["tp"], ex["fp"], ex["fn"]),
           "overlap_span": {"precision": round(op, 4), "recall": round(orr, 4),
                            "f1": round(2 * op * orr / (op + orr), 4) if op + orr else 0.0},
           "skill_level": prf(sk["tp"], sk["fp"], sk["fn"])}
    return res, missed, spurious


def recall_by_vocabulary(gold: list[dict], predict, D) -> dict:
    """Overlap recall on gold spans the dictionary KNOWS (an alias) vs. spans it does NOT know. The dictionary's recall
    on unknown spans is ~0 by construction; that subset is where a learned model can add value."""
    hit = Counter(); tot = Counter()
    for doc in gold:
        p = [(s.start, s.end) for s in predict(doc["text"])]
        for s in doc["spans"]:
            k = "in_vocab" if doc["text"][s["start"]:s["end"]].lower() in D.alias_to_skill else "out_of_vocab"
            tot[k] += 1
            hit[k] += any(a < s["end"] and s["start"] < b for a, b in p)
    return {k: (round(hit[k] / tot[k], 4) if tot[k] else 0.0, tot[k]) for k in ("in_vocab", "out_of_vocab")}


def prelabel_agreement(gold: list[dict], prelabel_file: Path) -> dict:
    """How much the human changed the pre-labels: exact-span P/R/F1 of the pre-labels against the final gold.
    High agreement means the gold may be ANCHORED to the pre-labeller (which started from the dictionary)."""
    import json
    tasks = json.loads(prelabel_file.read_text(encoding="utf-8"))
    pre = {t["data"]["text"]: {(r["value"]["start"], r["value"]["end"]) for r in t["predictions"][0]["result"]}
           for t in tasks}
    tp = fp = fn = 0
    for doc in gold:
        if doc["text"] not in pre:
            continue
        g, p = {(s["start"], s["end"]) for s in doc["spans"]}, pre[doc["text"]]
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
    return prf(tp, fp, fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--ner", type=Path, action="append", default=[], help="fine-tuned model dir (repeatable)")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "nlp_evaluation.md")
    ap.add_argument("--prelabels", type=Path, help="Label Studio file the gold was pre-labelled from (bias check)")
    a = ap.parse_args()

    gold = read_jsonl(a.gold)
    D = load_dictionary()
    from jmi.nlp.normalize import get_normalizer
    norm = get_normalizer()
    systems = {"baseline: regex dictionary": lambda t: D.extract(t)}
    for m in a.ner:
        from jmi.nlp.ner import NERExtractor
        ext = NERExtractor(m)
        systems[f"ner:{m.name}"] = (lambda e: (lambda t: e.extract(t, normalizer=norm)))(ext)
        from jmi.skills.extract import extract_skills
        systems[f"application: {m.name} + neural normalization"] = (lambda e: (lambda t: extract_skills(t, ner=e, normalizer=norm)))(ext)

    rows, errors, vocab = [], [], []
    for name, fn in systems.items():
        if not name.startswith("application"):
            v = recall_by_vocabulary(gold, fn, D)
            vocab.append({"system": name, "recall: skills the dictionary knows": v["in_vocab"][0],
                          "recall: skills the dictionary doesn't know": v["out_of_vocab"][0],
                          "gold spans (known / unknown)": f"{v['in_vocab'][1]} / {v['out_of_vocab'][1]}"})
        res, missed, spurious = evaluate(gold, fn, norm)
        for view, mets in res.items():
            rows.append({"system": name, "view": view, **{k: mets[k] for k in ("precision", "recall", "f1")}})
        errors.append(f"**{name}** — most often missed: {', '.join(f'{k} ({v})' for k, v in missed.most_common(8))}"
                      f"  \nmost often spurious: {', '.join(f'{k} ({v})' for k, v in spurious.most_common(8))}")
    table = pd.DataFrame(rows)
    md = ["# Skill-extraction evaluation", "", f"Gold file: `{a.gold}` — {len(gold)} documents, "
          f"{sum(len(d['spans']) for d in gold)} annotated spans.", "",
          "> If the gold file is `synthetic_gold.jsonl`, these numbers only prove the code works. "
          "Report numbers from your own hand-annotated `gold.jsonl`.", "",
          table.to_markdown(index=False), "",
          "## Recall on skills the dictionary knows vs. doesn't know (overlap view)", "",
          pd.DataFrame(vocab).to_markdown(index=False), ""]
    if a.prelabels:
        ag = prelabel_agreement(gold, a.prelabels)
        md += ["## Pre-labelling bias check", "",
               f"Pre-labels vs. final gold (exact span): precision {ag['precision']}, recall {ag['recall']}, "
               f"F1 {ag['f1']}; the annotator removed {ag['fp']} pre-labelled spans and added {ag['fn']}. "
               "Because the pre-labels started from the dictionary, high agreement favours the dictionary baseline.", ""]
        print(f"\nPre-labels vs gold: {ag}")
    md += ["## Error analysis", "", *errors, ""]
    a.out.write_text("\n".join(md), encoding="utf-8")
    print(table.to_string(index=False))
    print("\n" + pd.DataFrame(vocab).to_string(index=False))
    print(f"\nReport: {a.out}")


if __name__ == "__main__":
    main()
