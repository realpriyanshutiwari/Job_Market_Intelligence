"""The main product flow: upload a resume ->
  1. which ROLES you can apply for (scored against every role, not one you pick in advance),
  2. which OPENINGS to apply to (real postings, de-duplicated, with links),
  3. what to ADD to your resume (keywords your experience already shows, things your openings ask for, things to learn),
  4. resume checks (sections, achievement-style bullets, links, length).

Neural-only: skills come from the JobBERT NER model, hidden skills from calibrated semantic evidence, resume
structure/bullets/career stage from few-shot sentence classifiers. Plain preprocessing only parses formats
(dates -> years of experience, URLs, word counts); it never decides what text means.

Usage (CLI):  python -m jmi.ranking.advisor path/to/resume.pdf
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from jmi.db import query_df
from jmi.ranking.matcher import DEFAULT_WEIGHTS, Candidate, JobMatcher
from jmi.ranking.skill_gap import skill_gap
from jmi.skills.dictionary import load_dictionary

STRONG_FIT, POSSIBLE_FIT = 0.40, 0.25
GOOD_OPENING_COVERAGE = 0.60
SOFT_WEIGHT = 0.5
EVIDENCE_WEIGHT = {"strong": 0.75, "weak": 0.5}

YEARS_STATED = re.compile(r"(?i)(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:professional\s+|work\s+|hands-on\s+|industry\s+)?(?:experience|exp\b)")
DATE_RANGE = re.compile(r"(?i)(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})"
                        r"\s*(?:-|–|—|to)\s*(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?"
                        r"((?:19|20)\d{2}|present|current|now|till date|date)")
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
URL_RX = re.compile(r"(?i)(?:https?://|www\.)\S+|(?:github|gitlab|kaggle|linkedin)\.com/\S+")
PLACEHOLDER_URL = re.compile(r"(?i)(your[-_]?(profile|username|name|handle)|username|example\.com|xxxx)")


def _year_month(year: str, month: str | None, end: bool) -> float:
    m = MONTHS.get((month or "")[:3].lower(), 12 if end else 1)
    return int(year) + (m - 1) / 12


def estimate_years(text: str, current_year: float | None = None) -> float | None:
    """Years of work experience. WHICH lines describe work is decided by the neural section classifier
    (education/project dates never count); the dates on those lines are then parsed and merged (overlapping jobs
    are not double-counted). Returns None when no work dates or stated durations exist."""
    import datetime as dt

    from jmi.nlp.segment import resume_sections
    now = current_year or (dt.date.today().year + (dt.date.today().month - 1) / 12)
    sec = resume_sections(text)
    work_lines = [l for l, s in sec if s == "experience"]
    stated = [float(x) for l, s in sec if s in ("experience", "summary") for x in YEARS_STATED.findall(l) if 0 < float(x) <= 45]
    spans = []
    for line in work_lines:
        for m1, y1, m2, y2 in DATE_RANGE.findall(line):
            start = _year_month(y1, m1, end=False)
            end = now if not y2[:1].isdigit() else _year_month(y2, m2, end=True)
            if 0 <= end - start <= 45:
                spans.append((start, end))
    merged, cur_end = 0.0, None
    for st, en in sorted(spans):
        if cur_end is not None and st <= cur_end:
            if en > cur_end:
                merged += en - cur_end
                cur_end = en
        else:
            merged += en - st
            cur_end = en
    from_ranges = round(merged, 1) if spans else None
    if stated and from_ranges is not None:
        return max(max(stated), from_ranges)
    return max(stated) if stated else from_ranges


def seniority_from_years(years: float | None) -> str | None:
    if years is None:
        return None
    return "Junior" if years < 2 else "Mid" if years < 5 else "Senior" if years < 9 else "Lead"


def career_stage(text: str, years: float | None, current_year: int | None = None) -> str | None:
    """Level from work years when they exist; otherwise the neural career-stage classifier reads the summary:
    a fresher (student / recent graduate) is matched as Junior."""
    if years:
        return seniority_from_years(years)
    from jmi.nlp.segment import career_stage_neural
    stage, _ = career_stage_neural(text)
    return "Junior" if stage == "fresher" else None


def resume_checks(text: str) -> list[dict]:
    """Resume checks. Sections and bullet quality are judged by neural classifiers; URLs and length are format checks."""
    from jmi.nlp.segment import classify_bullets, sections_present
    out = []
    words = len(text.split())
    present = sections_present(text)
    if "skills" not in present:
        out.append({"check": "Dedicated Skills section", "status": "missing",
                    "advice": "Add a 'Skills' section listing your tools (SQL, Python, Power BI...). Applicant-tracking "
                              "systems and recruiters scan for it first."})
    if "projects" not in present and "experience" not in present:
        out.append({"check": "Projects or experience", "status": "missing",
                    "advice": "Add 2–3 projects (or jobs) with the tools used and the result: they are the evidence "
                              "recruiters look for."})
    bullets = classify_bullets(text)
    achievements = [b for b in bullets if b[1] == "achievement"]
    duties = sorted([b for b in bullets if b[1] == "duty"], key=lambda b: b[2], reverse=True)
    if len(bullets) >= 3 and len(achievements) / len(bullets) < 0.4:
        examples = "; ".join(f'"{d[0][:90]}"' for d in duties[:2])
        out.append({"check": "Achievements vs duties", "status": f"{len(achievements)} of {len(bullets)} bullets show impact",
                    "advice": "Rewrite task-style bullets as results (what changed, by how much)."
                              + (f" For example: {examples}" if examples else "")})
    urls = URL_RX.findall(text)
    bad = [u for u in urls if PLACEHOLDER_URL.search(u)]
    if bad:
        out.append({"check": "Links point to placeholders", "status": bad[0][:60],
                    "advice": "A link in your resume still points to a template address. Recruiters who click it reach "
                              "a missing page. Replace it with your real LinkedIn/GitHub URL and re-export the PDF."})
    elif not urls:
        out.append({"check": "Links to your work", "status": "no URL found",
                    "advice": "Add a GitHub, portfolio or Kaggle link as a visible URL (github.com/yourname). "
                              "Data hiring managers like to see code."})
    if words < 200:
        out.append({"check": "Length", "status": f"{words} words",
                    "advice": "Quite short. Describe what you built, with which tools, and the outcome, for each role/project."})
    elif words > 1300:
        out.append({"check": "Length", "status": f"{words} words",
                    "advice": "Long (likely 3+ pages). Keep the most relevant 1–2 pages for the roles below."})
    return out


@dataclass
class RoleFit:
    role: str
    score: float
    skill_fit: float
    semantic_fit: float
    verdict: str
    n_openings: int
    have: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


@dataclass
class Advice:
    years: float | None
    seniority: str | None
    skills: list[str]
    roles: list[RoleFit]
    openings: pd.DataFrame
    additions: pd.DataFrame
    checks: list[dict]

    def to_markdown(self) -> str:
        md = ["# Resume advice", "",
              f"Estimated experience: **{self.years if self.years is not None else 'unknown'} years** "
              f"→ level used: **{self.seniority or 'not set'}**", "",
              f"Skills found ({len(self.skills)}): {', '.join(self.skills) or '—'}", "", "## Roles you can apply for", ""]
        for r in self.roles:
            md.append(f"- **{r.role}**: {r.verdict} (you evidence {r.skill_fit:.0%} of its core skills; "
                      f"{r.n_openings} openings fit you). Missing: {', '.join(r.missing[:5]) or '—'}")
        md += ["", "## Openings to apply to", ""]
        for o in self.openings.itertuples():
            md.append(f"- [{o.title}]({o.job_link}) — {o.company or ''}, {o.location or ''} "
                      f"(fit {o.fit:.0%}; you have {', '.join(o.matched_skills[:5]) or '—'}; "
                      f"missing {', '.join(o.missing_skills[:4]) or '—'})")
        md += ["", "## What to add to your resume", ""]
        for a in self.additions.itertuples():
            md.append(f"- **{a.action}: {a.skill}**. {a.why}")
        md += ["", "## Resume checks", ""] + [f"- **{c['check']}** ({c['status']}): {c['advice']}" for c in self.checks]
        md += ["", "_Decision support, not a guarantee. 'Missing' means the resume text doesn't show it, "
               "not that you don't have it._"]
        return "\n".join(md)


def role_profiles(min_pct: float = 10.0) -> pd.DataFrame:
    return query_df("""SELECT role_family, skill, category, pct_of_role FROM analytics.skill_demand
                       WHERE in_taxonomy AND pct_of_role >= :m""", {"m": min_pct})


def recommend_roles(m: JobMatcher, cand: Candidate, sig: pd.DataFrame) -> list[RoleFit]:
    prof = role_profiles()
    have = cand.resolve_skills()
    from jmi.nlp.semantic_evidence import get_semantic_evidence
    sem_ev = get_semantic_evidence()
    semantic = sem_ev.find(cand.text, exclude=have)
    weight = {k: EVIDENCE_WEIGHT["strong" if v.strong else "weak"] for k, v in semantic.items()}
    sem_by_role = sig.groupby("role_family")["semantic"].apply(lambda s: s.nlargest(10).mean())
    sem_rel = (sem_by_role / sem_by_role.max()).fillna(0) if sem_by_role.max() > 0 else sem_by_role * 0
    fits = []
    for role, g in prof.groupby("role_family"):
        w = g["pct_of_role"].to_numpy() * np.where(g["category"].to_numpy() == "soft_skills", SOFT_WEIGHT, 1.0)
        got = np.array([1.0 if sk in have else weight.get(sk, 0.0) for sk in g["skill"]])
        skill_fit = float((w * got).sum() / w.sum()) if w.sum() else 0.0
        jobs = sig[(sig["role_family"] == role)]
        good = jobs[(jobs["skills"] >= GOOD_OPENING_COVERAGE) & (jobs["role"] >= 0.75)]
        n_open = int(good["text_hash"].nunique())
        tech = g[g["category"] != "soft_skills"].sort_values("pct_of_role", ascending=False)
        fits.append(RoleFit(
            role=role, skill_fit=skill_fit, semantic_fit=float(sem_rel.get(role, 0.0)),
            score=round(0.65 * skill_fit + 0.35 * float(sem_rel.get(role, 0.0)), 4),
            verdict="",
            n_openings=n_open,
            have=[s for s in tech["skill"] if s in have or weight.get(s) == EVIDENCE_WEIGHT["strong"]],
            missing=[s for s in tech["skill"] if s not in have and s not in semantic]))
    best = max((f.skill_fit for f in fits), default=0.0)
    for f in fits:
        if f.skill_fit >= max(STRONG_FIT, 0.85 * best):
            f.verdict = "Strong fit"
        elif f.skill_fit >= max(POSSIBLE_FIT, 0.60 * best):
            f.verdict = "Possible fit"
        else:
            f.verdict = "Stretch"
    tier = {"Strong fit": 0, "Possible fit": 1, "Stretch": 2}
    # Verdict candidate ke best role ke relative hai, fixed title se alag calculation chalti hai.
    return sorted(fits, key=lambda f: (tier[f.verdict], -f.score))


def what_to_add(text: str, cand: Candidate, best_roles: list[str], openings: pd.DataFrame,
                seniority: str | None) -> pd.DataFrame:
    """One ranked list mixing three kinds of advice, cheapest wins first:
    1. 'Make it explicit'   you show related evidence (e.g. PyTorch) but never name the skill (Deep Learning)
    2. 'Add if you have it' a skill most of your best-matching openings ask for that the resume never mentions
    3. 'Learn'              high-demand core skill of your target role with no evidence at all."""
    rows = []
    n_open = max(len(openings), 1)
    freq = pd.Series([s for lst in openings["missing_skills"] for s in lst]).value_counts() if len(openings) else pd.Series(dtype=int)
    D = load_dictionary()
    for role in best_roles[:2]:
        for it in skill_gap(text, role, seniority, confirmed_skills=cand.skills):
            if it.status == "Matched" or it.category == "soft_skills":
                continue
            in_openings = int(freq.get(it.skill, 0))
            if it.status == "Partial" and it.strength == "strong":
                action, base = "Add the keyword", 3.0
            elif it.status == "Partial":
                action, base = "Add if you have it", 2.5
            elif in_openings >= max(2, 0.25 * n_open):
                action, base = "Add if you have it", 2.0
            elif it.similar_to:
                action, base = "Quick to learn", 1.5
            else:
                action, base = "Learn", 1.0
            weeks = D.effort.get(it.skill, 2) * (0.5 if it.similar_to else 1)
            why = (f"asked for in {it.importance:.0f}% of {role} postings"
                   + (f" and in {in_openings} of your {n_open} best-matching openings" if in_openings else "")
                   + (f". {it.evidence}" if it.status == "Partial" else "")
                   + (f". Similar to {', '.join(it.similar_to)}, which you know" if it.similar_to else "")
                   + (f" (~{weeks:.0f} weeks to learn)" if action in ("Learn", "Quick to learn") and weeks else ""))
            rows.append({"action": action, "skill": it.skill, "role": role,
                         "priority": round(base + it.importance / 100 + in_openings / n_open, 3), "why": why})
    if not rows:
        return pd.DataFrame(columns=["action", "skill", "role", "priority", "why"])
    df = pd.DataFrame(rows).sort_values("priority", ascending=False).drop_duplicates("skill")
    return df.head(12).reset_index(drop=True)


def advise(text: str, matcher: JobMatcher, skills: set[str] | None = None, seniority: str | None = None,
           country: str | None = None, n_openings: int = 15) -> Advice:
    years = estimate_years(text)
    level = seniority or career_stage(text, years)
    cand = Candidate(text=text, target_role=None, seniority=level, skills=set(skills or []), country=country)
    have = cand.resolve_skills()
    sig = matcher.signals(cand)
    roles = recommend_roles(matcher, cand, sig)
    top_roles = [r.role for r in roles if r.verdict != "Stretch"][:3] or [roles[0].role]
    pool = sig[sig["role_family"].isin(top_roles)].copy()
    w = DEFAULT_WEIGHTS
    pool["fit"] = w["semantic"] * pool["semantic"] + w["skills"] * pool["skills"] + w["role"] * pool["role"]
    pool = pool.sort_values("fit", ascending=False)
    pool["n_same_text"] = pool.groupby("text_hash")["job_id"].transform("size")
    pool = pool.drop_duplicates("text_hash").head(n_openings).copy()
    from jmi.nlp.semantic_evidence import get_semantic_evidence
    effective = have | set(get_semantic_evidence().find(text, exclude=have))
    expl = [matcher._explain(j, effective) for j in pool["job_id"]]
    pool["matched_skills"] = [e[0] for e in expl]
    pool["missing_skills"] = [e[1] for e in expl]
    additions = what_to_add(text, cand, top_roles, pool, level)
    return Advice(years=years, seniority=level, skills=sorted(have), roles=roles, openings=pool.reset_index(drop=True),
                  additions=additions, checks=resume_checks(text))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from jmi.app.resume import extract_resume_text
    p = Path(sys.argv[1])
    txt, warn = extract_resume_text(p.read_bytes(), p.name)
    if warn:
        print("warning:", warn)
    print(advise(txt, JobMatcher()).to_markdown())
