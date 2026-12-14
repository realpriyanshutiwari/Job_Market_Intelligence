"""Phase 4 — Run a skill extractor over all job descriptions and store the results.

Writes:
* nlp.skill_mentions  — every span, with model name/version and score
* core.job_skills     — normalized skills with source = 'baseline_dict' or 'ner_model'
  so SQL can compare "what LinkedIn listed" vs "what the text actually says".

Usage:  python -m jmi.nlp.extract_jobs --system baseline
        python -m jmi.nlp.extract_jobs --system ner --model models/ner-skill
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jmi.config import MODELS_DIR
from jmi.db import connect_raw, query_df
from jmi.skills.dictionary import load_dictionary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["ner", "baseline"], default="ner")
    ap.add_argument("--model", type=Path, default=MODELS_DIR / "ner-skill")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    D = load_dictionary()
    if a.system == "baseline":
        extract, name, version, source = D.extract, "baseline_dict", "taxonomy-v1", "baseline_dict"
    else:
        from jmi.nlp.ner import NERExtractor
        from jmi.nlp.normalize import get_normalizer
        ner, norm = NERExtractor(a.model), get_normalizer()
        extract = lambda t: ner.extract(t, normalizer=norm)  # noqa: E731
        name, version, source = "ner_model", a.model.name, "ner_model"

    df = query_df("""SELECT d.job_id, d.cleaned_text FROM core.job_descriptions d JOIN core.jobs j USING (job_id)
                     WHERE j.role_family <> 'Other' ORDER BY d.job_id""" + (f" LIMIT {int(a.limit)}" if a.limit else ""))
    skill_ids = dict(query_df("SELECT canonical_name, skill_id FROM core.skills").itertuples(index=False))

    n_mentions = n_links = 0
    with connect_raw() as conn:
        conn.execute("DELETE FROM nlp.skill_mentions WHERE model_name = %s AND model_version = %s", (name, version))
        conn.execute("DELETE FROM core.job_skills WHERE source = %s", (source,))
        with conn.cursor() as cur:
            for r in df.itertuples():
                spans = extract(r.cleaned_text)
                ment, links = [], {}
                for s in spans:
                    sid = skill_ids.get(s.skill) if s.skill else None
                    ment.append((r.job_id, s.start, s.end, s.text, sid, name, version, s.score))
                    if sid and (sid not in links or s.score > links[sid][1]):
                        links[sid] = (s.text, s.score)
                cur.executemany("INSERT INTO nlp.skill_mentions VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", ment)
                cur.executemany("INSERT INTO core.job_skills (job_id, skill_id, source, raw_mention, confidence) "
                                "VALUES (%s,%s,%s,%s,%s)", [(r.job_id, sid, source, t, sc) for sid, (t, sc) in links.items()])
                n_mentions += len(ment)
                n_links += len(links)
        conn.execute("INSERT INTO nlp.model_runs (task, model_name, model_version, metrics) VALUES "
                     "('skill_extraction', %s, %s, %s)",
                     (name, version, json.dumps({"docs": len(df), "mentions": n_mentions, "job_skill_links": n_links})))
        conn.commit()
    print(f"{name}/{version}: {len(df):,} docs, {n_mentions:,} mentions, {n_links:,} job-skill links")


if __name__ == "__main__":
    main()
