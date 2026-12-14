"""Phase 5 — Evidence-based skill-gap report and prioritized learning roadmap.

Status per requirement of the target role:
All evidence is NEURAL (no rules at inference):
* Matched         — the skill NER model found the skill in the resume (we show the sentence it came from).
* Partial         — not named, but a resume sentence describes it by MEANING (calibrated semantic evidence).
                    "strong" when clearly above the threshold (advice: add the keyword), "weak" otherwise.
* Not evidenced   — nothing in the profile shows it. This does NOT mean the person lacks the skill.
                    If a tool you know is close in embedding space (Snowflake ~ Redshift), it is marked quick to learn.

Roadmap priority (higher = learn sooner), every factor shown to the user:
    priority = importance × gap × distinctiveness / sqrt(1 + effort_weeks)
    importance       = share of target-role postings asking for the skill
    gap              = 1.0 not evidenced, 0.4 partial
    distinctiveness  = clip(lift vs all roles, 0.75, 1.5)  -> slight boost for role-specific skills
Then reordered so missing prerequisites always come first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from jmi.db import query_df
from jmi.skills.dictionary import load_dictionary
from jmi.skills.inference import similar_known


@dataclass
class GapItem:
    skill: str
    status: str
    importance: float
    evidence: str
    category: str
    similar_to: list[str] = field(default_factory=list)
    strength: str = ""


def role_requirements(role: str, min_pct: float = 10.0, seniority: str | None = None) -> pd.DataFrame:
    df = query_df("""SELECT skill, category, pct_of_role, lift_vs_all_roles, cohort_size
                     FROM analytics.skill_demand
                     WHERE role_family = :r AND in_taxonomy AND pct_of_role >= :m
                     ORDER BY pct_of_role DESC""", {"r": role, "m": min_pct})
    if seniority:
        sen = query_df("""SELECT skill, pct_of_cohort FROM analytics.skill_by_seniority
                          WHERE role_family = :r AND seniority = :s""", {"r": role, "s": seniority})
        if not sen.empty:
            df = df.merge(sen, on="skill", how="left")
            df["pct_of_role"] = df["pct_of_cohort"].fillna(df["pct_of_role"])
            df = df.drop(columns="pct_of_cohort").sort_values("pct_of_role", ascending=False)
    return df


def evidence_snippet(text: str, start: int, end: int, width: int = 45) -> str:
    a, b = max(0, start - width), min(len(text), end + width)
    return ("…" if a else "") + text[a:start] + "**" + text[start:end] + "**" + text[end:b] + ("…" if b < len(text) else "")


def skill_gap(profile_text: str, role: str, seniority: str | None = None,
              confirmed_skills: set[str] | None = None) -> list[GapItem]:
    from jmi.nlp.semantic_evidence import get_semantic_evidence
    from jmi.skills.extract import AUTO_ACCEPT_SCORE, extract_skills
    hits = {h.skill: h for h in extract_skills(profile_text) if h.in_taxonomy}
    have = set(confirmed_skills) if confirmed_skills else {k for k, h in hits.items() if h.score >= AUTO_ACCEPT_SCORE}
    sem = get_semantic_evidence()
    semantic = sem.find(profile_text, exclude=have)
    req = role_requirements(role, seniority=seniority)
    items = []
    for r in req.itertuples():
        if r.skill in have:
            h = hits.get(r.skill)
            ev = (evidence_snippet(profile_text, h.start, h.end) + f"  (model confidence {h.score:.2f})"
                  if h and h.end > h.start else "confirmed by you")
            items.append(GapItem(r.skill, "Matched", r.pct_of_role, ev, r.category))
        elif r.skill in semantic:
            score, sentence, strong = semantic[r.skill]
            items.append(GapItem(
                r.skill, "Partial", r.pct_of_role,
                (f"Your resume clearly describes it (similarity {score:.2f}): \"{sentence[:140]}\" but never uses the "
                 f"word \"{r.skill}\". Add the keyword: recruiters and applicant-tracking systems search for it.")
                if strong else
                (f"Related experience found by meaning (similarity {score:.2f}): \"{sentence[:140]}\". "
                 f"If this work involved {r.skill}, name it explicitly."),
                r.category, strength="strong" if strong else "weak"))
        else:
            similar = similar_known(r.skill, have)
            note = (f" Similar to {', '.join(similar)}, which you know, so it should be quick to learn." if similar else "")
            items.append(GapItem(r.skill, "Not evidenced", r.pct_of_role,
                                 "No evidence in the submitted profile (this does not mean you lack it)." + note,
                                 r.category, similar_to=similar))
    return items


def learning_roadmap(items: list[GapItem], role: str, max_items: int = 10) -> pd.DataFrame:
    D = load_dictionary()
    lift = dict(query_df("SELECT skill, lift_vs_all_roles FROM analytics.skill_demand WHERE role_family = :r",
                         {"r": role}).itertuples(index=False))
    have = {i.skill for i in items if i.status == "Matched"}
    rows = []
    for it in items:
        if it.status == "Matched" or it.category == "soft_skills":
            continue
        gap = 1.0 if it.status == "Not evidenced" else 0.4
        raw_lift = float(lift.get(it.skill, 1.0) or 1.0)
        dist = min(1.5, max(0.75, raw_lift))
        effort = D.effort.get(it.skill, 2.0) * (0.5 if it.similar_to else 1.0)
        prio = (it.importance / 100) * gap * dist / math.sqrt(1 + effort)
        rows.append({"skill": it.skill, "status": it.status, "priority": round(prio, 4),
                     "pct_of_role_postings": it.importance, "lift": round(raw_lift, 2), "effort_weeks": effort,
                     "why": f"Asked for in {it.importance:.0f}% of {role} postings"
                            + (f"; {raw_lift:.1f}× more typical for this role than average" if raw_lift > 1.05 else "")
                            + (f"; ~{effort:.0f} weeks to learn" if effort else "")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("priority", ascending=False).head(max_items)
    ordered, seen = [], set()

    def visit(skill: str, depth: int = 0):
        if skill in seen or depth > 5:
            return
        for pre in D.prereqs.get(skill, []):
            if pre not in have:
                visit(pre, depth + 1)
        seen.add(skill)
        ordered.append(skill)

    for s in df["skill"]:
        visit(s)
    extra = [s for s in ordered if s not in set(df["skill"])]
    if extra:
        status_of = {i.skill: i.status for i in items}
        df = pd.concat([df, pd.DataFrame([{"skill": s, "status": f"Prerequisite ({status_of.get(s, 'not in role list')})",
                                           "priority": None,
                                           "pct_of_role_postings": None, "lift": None, "effort_weeks": D.effort.get(s),
                                           "why": "Needed before: " + ", ".join(
                                               t for t in df["skill"] if s in D.prereqs.get(t, []))
                                           or "prerequisite"} for s in extra])])
    df["order"] = df["skill"].map({s: i + 1 for i, s in enumerate(ordered)})
    return df.sort_values("order").reset_index(drop=True)


def clean_profile_text(text: str) -> str:
    """Keeps line structure (headings, bullets): see jmi.cleaning.text_rules.normalize_resume_text."""
    from jmi.cleaning.text_rules import normalize_resume_text
    return normalize_resume_text(text)
