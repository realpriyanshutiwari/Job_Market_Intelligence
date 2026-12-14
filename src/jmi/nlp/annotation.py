"""Phase 4 — Create the hand-annotated GOLD set (the only data you may report metrics on).

Step 1  export : sample N in-scope summaries (stratified by role) into Label Studio JSON, with the
                 dictionary's spans as PRE-annotations, so you correct rather than start from scratch.
Step 2  annotate in Label Studio (labeling config printed below), then export as JSON.
Step 3  import : convert the Label Studio export into data/annotations/gold.jsonl.

Usage:
  python -m jmi.nlp.annotation export --n 250
  python -m jmi.nlp.annotation import --ls-export ~/Downloads/project-1-export.json

Annotation guideline (keep it in your README):
  * Label a span as SKILL if it is a tool, technology, method, or competency a candidate could learn or prove.
  * Do NOT label: degrees, years of experience, job titles, company names, benefits.
  * Label the shortest complete name: "Apache Spark" (not "Apache Spark experience").
  * Lists: "Python/R" -> two spans.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jmi.config import ANNOTATION_DIR
from jmi.db import query_df
from jmi.skills.dictionary import load_dictionary

LABEL_CONFIG = """<View>
  <Labels name="label" toName="text"><Label value="SKILL" background="#7de2c3"/></Labels>
  <Text name="text" value="$text"/>
</View>"""


def texts_seen_in_training() -> set[str]:
    """text_hash of every description the NER model was trained on or selected with (ner_train[:train_docs] and
    ner_dev[:dev_docs], see models/ner-skill/training_info.json). Gold must come from UNSEEN texts, otherwise the
    evaluation measures memorization."""
    from jmi.config import MODELS_DIR, PROCESSED_DIR
    from jmi.nlp.ner import read_jsonl
    info_file = MODELS_DIR / "ner-skill" / "training_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    ids = []
    for name, key in (("ner_train.jsonl", "train_docs"), ("ner_dev.jsonl", "dev_docs")):
        path = PROCESSED_DIR / name
        if path.exists():
            recs = read_jsonl(path)
            ids += [r["job_id"] for r in recs[: info.get(key, len(recs))]]
    if not ids:
        return set()
    hashes = query_df("SELECT DISTINCT text_hash FROM core.job_descriptions WHERE job_id = ANY(:ids)",
                      {"ids": [int(i) for i in ids]})
    return set(hashes["text_hash"])


def export(n: int) -> Path:
    import math
    D = load_dictionary()
    seen = texts_seen_in_training()
    n_roles = int(query_df("SELECT count(DISTINCT role_family) AS k FROM core.jobs WHERE role_family <> 'Other'")["k"][0])
    df = query_df("""SELECT * FROM (
                       SELECT j.job_id, j.source_job_link, j.role_family, d.cleaned_text,
                              ROW_NUMBER() OVER (PARTITION BY j.role_family ORDER BY md5(j.source_job_link)) AS rn
                       FROM (SELECT DISTINCT ON (d.text_hash) d.*
                             FROM core.job_descriptions d
                             ORDER BY d.text_hash, d.job_id) d
                       JOIN core.jobs j USING (job_id)
                       WHERE j.role_family <> 'Other' AND NOT (d.text_hash = ANY(:seen))) s
                     WHERE rn <= :per_role""", {"per_role": max(1, math.ceil(n / max(n_roles, 1))), "seen": list(seen)})
    tasks = []
    for r in df.itertuples():
        pre = [{"from_name": "label", "to_name": "text", "type": "labels",
                "value": {"start": s.start, "end": s.end, "text": s.text, "labels": ["SKILL"]}} for s in D.extract(r.cleaned_text)]
        tasks.append({"data": {"text": r.cleaned_text, "job_link": r.source_job_link, "role_family": r.role_family},
                      "predictions": [{"model_version": "baseline_dict", "result": pre}]})
    out = ANNOTATION_DIR / "to_annotate_labelstudio.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    print(f"{len(tasks)} tasks -> {out}  ({len(seen):,} texts the model was trained on were excluded; "
          f"per role: {df['role_family'].value_counts().to_dict()})\n\nLabel Studio labeling config:\n{LABEL_CONFIG}")
    return out


def import_ls(export_path: Path) -> Path:
    D = load_dictionary()
    items = json.loads(Path(export_path).read_text(encoding="utf-8"))
    out = ANNOTATION_DIR / "gold.jsonl"
    kept = skipped = 0
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            done = [a for a in it.get("annotations") or [] if not a.get("was_cancelled")]
            if not done:
                skipped += 1
                continue
            kept += 1
            ann = done[-1].get("result", [])
            text = it["data"]["text"]
            spans = [{"start": a["value"]["start"], "end": a["value"]["end"],
                      "skill": D.normalize(text[a["value"]["start"]:a["value"]["end"]]) or text[a["value"]["start"]:a["value"]["end"]]}
                     for a in ann if a.get("type") == "labels"]
            f.write(json.dumps({"job_link": it["data"].get("job_link"), "text": text, "spans": spans}) + "\n")
    print(f"{kept} annotated docs -> {out}  ({skipped} tasks without a submitted annotation were left out)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--n", type=int, default=250)
    i = sub.add_parser("import"); i.add_argument("--ls-export", type=Path, required=True)
    a = ap.parse_args()
    export(a.n) if a.cmd == "export" else import_ls(a.ls_export)
