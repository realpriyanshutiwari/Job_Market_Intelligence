"""Optional REST API exposing the same logic as the Streamlit app.

Run:  uvicorn jmi.app.api:app --reload      then open http://localhost:8000/docs
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from jmi.ranking.matcher import Candidate, JobMatcher
from jmi.ranking.skill_gap import learning_roadmap, skill_gap
from jmi.skills.dictionary import load_dictionary

app = FastAPI(title="Job Market Intelligence API", version="0.1.0")


class Profile(BaseModel):
    text: str = Field(..., min_length=20)
    target_role: str | None = None
    seniority: str | None = "Mid"
    skills: list[str] | None = None
    country: str | None = None


@lru_cache(maxsize=1)
def matcher() -> JobMatcher:
    return JobMatcher()


@app.get("/nlp/status")
def nlp_status():
    """Which neural models are loaded (or which are missing and how to get them)."""
    from jmi.nlp.encoder import status
    return status()


@app.post("/resume/advise")
def resume_advise(p: Profile):
    """Main flow: roles you can apply for, openings, what to add to your resume, resume checks."""
    from jmi.ranking.advisor import advise
    a = advise(p.text, matcher(), skills=set(p.skills or []) or None, seniority=p.seniority if p.seniority != "Mid" else None,
               country=p.country)
    return {"years": a.years, "seniority": a.seniority, "skills": a.skills,
            "roles": [r.__dict__ for r in a.roles],
            "openings": a.openings[["job_id", "title", "company", "location", "role_family", "seniority", "job_link",
                                    "fit", "matched_skills", "missing_skills"]].to_dict(orient="records"),
            "what_to_add": a.additions.to_dict(orient="records"), "checks": a.checks, "markdown": a.to_markdown()}


@app.post("/skills/extract")
def extract(p: Profile):
    return [{"start": s.start, "end": s.end, "text": s.text, "skill": s.skill} for s in load_dictionary().extract(p.text)]


@app.post("/jobs/match")
def match(p: Profile, k: int = 20):
    cand = Candidate(text=p.text, target_role=p.target_role, seniority=p.seniority,
                     skills=set(p.skills or []), country=p.country)
    return matcher().rank(cand, k=k).to_dict(orient="records")


@app.post("/skills/gap")
def gap(p: Profile):
    items = skill_gap(p.text, p.target_role or "Data Scientist", p.seniority, set(p.skills or []))
    return {"items": [i.__dict__ for i in items],
            "roadmap": learning_roadmap(items, p.target_role or "Data Scientist").to_dict(orient="records")}
