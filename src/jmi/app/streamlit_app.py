"""Phase 6 — Streamlit app: market dashboard, job matcher, skill-gap report.

Run:  streamlit run src/jmi/app/streamlit_app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from jmi.app.resume import extract_resume_text
from jmi.db import query_df
from jmi.ranking.matcher import DEFAULT_WEIGHTS, Candidate, JobMatcher
from jmi.ranking.skill_gap import clean_profile_text, learning_roadmap, skill_gap
from jmi.skills.dictionary import load_dictionary

st.set_page_config(page_title="Job Market Intelligence", layout="wide")
SENIORITIES = ["Intern", "Junior", "Mid", "Senior", "Lead"]


@st.cache_data(ttl=3600)
def q(sql: str, **params) -> pd.DataFrame:
    return query_df(sql, params)


@st.cache_resource
def matcher() -> JobMatcher:
    return JobMatcher()


def countries_list() -> list[str]:
    return ["(any)"] + q("SELECT DISTINCT country FROM core.jobs WHERE country IS NOT NULL ORDER BY 1")["country"].tolist()


def profile_input(key: str) -> str:
    """Resume PDF/DOCX/TXT upload OR pasted text. Extracted text is shown and editable, because PDF
    extraction can garble columns and tables — the user stays in control of what gets analysed."""
    up = st.file_uploader("Upload resume (PDF, DOCX or TXT) — processed in memory, not stored",
                          type=["pdf", "docx", "txt"], key=f"up_{key}")
    extracted, warning = ("", None)
    if up is not None:
        extracted, warning = extract_resume_text(up.getvalue(), up.name)
        if warning:
            st.warning(warning)
    return st.text_area("Profile / resume text", value=extracted, height=200, key=f"txt_{key}_{up.name if up else ''}")


def skill_picker(text: str, key: str) -> set[str]:
    """Skills read by the NER model. Confident ones are pre-selected; the user confirms the rest."""
    from jmi.skills.extract import AUTO_ACCEPT_SCORE, extract_skills
    D = load_dictionary()
    hits = extract_skills(text)
    conf = {}
    for h in hits:
        if h.in_taxonomy:
            conf[h.skill] = max(conf.get(h.skill, 0.0), h.score)
    sure = sorted(s for s, c in conf.items() if c >= AUTO_ACCEPT_SCORE)
    unsure = sorted(s for s, c in conf.items() if c < AUTO_ACCEPT_SCORE)
    picked = set(st.multiselect("Skills the language model found in your resume. Remove wrong ones, add missing ones.",
                                D.skills, default=sure, key=f"{key}_skills"))
    if unsure:
        picked |= set(st.multiselect("Less sure about these (model confidence below "
                                     f"{AUTO_ACCEPT_SCORE:.0%}). Keep the ones that are right:",
                                     unsure, default=[], key=f"{key}_unsure"))
    new = sorted({h.mention for h in hits if not h.in_taxonomy and h.score >= AUTO_ACCEPT_SCORE})
    if new:
        st.caption("Other skills the model found that aren't in the market data yet, so they aren't scored: "
                   + ", ".join(new[:15]))
    return picked



roles = q("SELECT DISTINCT role_family FROM analytics.skill_demand ORDER BY 1")["role_family"].tolist()
st.title("AI Job Market Intelligence")
with st.sidebar.expander("NLP components in use", expanded=False):
    from jmi.nlp.encoder import status as nlp_status
    for comp, state in nlp_status().items():
        st.markdown(f"**{comp}**: {state}")
    st.caption("All language understanding is neural. A component marked MISSING needs its model: the message says how to get it.")
_missing = {c: s for c, s in nlp_status().items() if s.startswith("MISSING") and c != "title classifier"}
if _missing:
    st.error("A required model is missing, so resumes can't be read yet:\n\n"
             + "\n".join(f"- **{c}**: {s[9:]}" for c, s in _missing.items()))
    st.stop()
st.caption("Decision support, not a hiring guarantee. Percentages are shares of postings with a skills list; "
           "n is always shown.")
tab_advisor, tab_market, tab_match, tab_gap = st.tabs(
    ["Resume advisor", "Market", "Job matcher", "Skill gap & roadmap"])

with tab_advisor:
    st.subheader("Upload your resume. See which roles and openings fit, and what to add.")
    text0 = profile_input("advisor")
    if text0.strip():
        from jmi.ranking.advisor import advise, career_stage, estimate_years
        years = estimate_years(text0)
        guess = career_stage(text0, years)
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated experience", f"{years:g} yrs" if years is not None else "unknown",
                  help="Dates on the lines the neural section classifier reads as work experience (education ignored).")
        level = c2.selectbox("Your level (correct it if wrong)", SENIORITIES,
                             index=SENIORITIES.index(guess) if guess else 2, key="adv_level")
        ctry = c3.selectbox("Country", countries_list(), key="adv_country")
        skills0 = skill_picker(text0, "adv")
        with st.spinner("Matching against every opening..."):
            adv = advise(clean_profile_text(text0), matcher(), skills=set(skills0), seniority=level,
                         country=None if ctry == "(any)" else ctry)

        st.markdown("### 1 · Roles you can apply for")
        for r in adv.roles:
            with st.container(border=True):
                st.markdown(f"**{r.role}**: {r.verdict} · you evidence **{r.skill_fit:.0%}** of its "
                            f"core skills · **{r.n_openings}** distinct openings fit you")
                st.caption("You have: " + (", ".join(r.have[:10]) or "—") + "   ·   Missing: " + (", ".join(r.missing[:8]) or "—"))

        st.markdown("### 2 · Openings to apply to")
        for o in adv.openings.itertuples():
            with st.container(border=True):
                st.markdown(f"**[{o.title}]({o.job_link})** · {o.company or ''} · {o.location or ''}  \n"
                            f"`{o.role_family}` · `{o.seniority}` · fit **{o.fit:.0%}**"
                            + (f" · same ad posted {o.n_same_text - 1} more time(s)" if o.n_same_text > 1 else ""))
                st.caption("You have: " + (", ".join(o.matched_skills[:8]) or "—") + "   ·   Missing: " + (", ".join(o.missing_skills[:6]) or "—"))
        st.caption("Postings were collected in January 2024, so many will have closed. Use them to see which kinds of job fit you.")

        st.markdown("### 3 · What to add to your resume")
        for a in adv.additions.itertuples():
            st.markdown(f"**{a.action}: {a.skill}**  \n<small>{a.why}</small>",
                        unsafe_allow_html=True)
        if adv.checks:
            st.markdown("### 4 · Resume checks")
            for c in adv.checks:
                st.markdown(f"- **{c['check']}** ({c['status']}): {c['advice']}")
        st.download_button("Download this advice (Markdown)", adv.to_markdown(), file_name="resume_advice.md")
        st.caption("Decision support, not a guarantee. 'Missing' means your resume doesn't show it, "
                   "not that you don't have the skill.")

with tab_market:
    cohorts = q("SELECT role_family, n_jobs, n_unique_descriptions, pct_duplicate_postings FROM analytics.role_cohorts "
                "WHERE seniority IS NULL ORDER BY n_jobs DESC")
    cols = st.columns(len(cohorts))
    for c, r in zip(cols, cohorts.itertuples()):
        c.metric(r.role_family, f"{r.n_unique_descriptions:,}", f"{r.n_jobs:,} postings", delta_color="off",
                 help=f"{r.n_unique_descriptions:,} distinct job descriptions; {r.pct_duplicate_postings}% of the "
                      f"{r.n_jobs:,} postings are copies of the same ad and are not counted again.")
    st.caption("Big number = distinct job descriptions (copies of the same ad counted once). Small number = all postings.")

    role = st.selectbox("Role", roles, key="mrole")
    top_n = st.slider("Top N skills", 5, 30, 15)
    hide_soft = st.checkbox("Hide soft skills", True)
    sd = q("SELECT * FROM analytics.skill_demand WHERE role_family = :r AND in_taxonomy ORDER BY rank_in_role", r=role)
    if hide_soft:
        sd = sd[sd["category"] != "soft_skills"]
    sd = sd.head(top_n)
    n = int(sd["cohort_size"].iloc[0]) if len(sd) else 0
    c1, c2 = st.columns(2)
    bars = sd.iloc[::-1].assign(err_hi=lambda d: d["ci95_high"] - d["pct_of_role"],
                                err_lo=lambda d: d["pct_of_role"] - d["ci95_low"])
    c1.plotly_chart(px.bar(bars, x="pct_of_role", y="skill", orientation="h", error_x="err_hi", error_x_minus="err_lo",
                           labels={"pct_of_role": f"% of {role} postings (n={n:,}), 95% interval", "skill": ""},
                           title=f"Most requested skills — {role}"), width="stretch")
    c2.plotly_chart(px.scatter(sd, x="pct_of_role", y="lift_vs_all_roles", hover_name="skill", color="category",
                               labels={"pct_of_role": "% of role postings", "lift_vs_all_roles": "Lift vs all data roles"},
                               title="Common vs distinctive (lift > 1 = more typical for this role)"),
                    width="stretch")

    st.subheader("Compare roles")
    rc = q("SELECT * FROM analytics.role_comparison ORDER BY spread_pct_points DESC NULLS LAST LIMIT 25")
    st.dataframe(rc.set_index("skill").dropna(axis=1, how="all").style.format("{:.1f}", na_rep="–")
                 .background_gradient(axis=None, cmap="Greens"),
                 width="stretch")

    st.subheader("Skills that go together")
    pairs = q("""SELECT c.* FROM analytics.skill_cooccurrence c
                 JOIN core.skills a ON a.canonical_name = c.skill_a AND a.in_taxonomy AND a.category <> 'soft_skills'
                 JOIN core.skills b ON b.canonical_name = c.skill_b AND b.in_taxonomy AND b.category <> 'soft_skills'
                 ORDER BY c.n_together DESC LIMIT 600""")
    opts = sorted(set(pairs["skill_a"]) | set(pairs["skill_b"]))
    skill_pick = st.selectbox("Skill", opts, index=opts.index("SQL") if "SQL" in opts else 0)
    st.dataframe(pairs[(pairs["skill_a"] == skill_pick) | (pairs["skill_b"] == skill_pick)]
                 .sort_values("lift", ascending=False).head(15),
                 width="stretch", hide_index=True)

with tab_match:
    text = profile_input("match")
    c1, c2, c3 = st.columns(3)
    target = c1.selectbox("Target role", ["(any)"] + roles)
    from jmi.ranking.advisor import career_stage, estimate_years
    _guess = career_stage(text, estimate_years(text)) if text.strip() else None
    sen = c2.selectbox("Your seniority", SENIORITIES, index=SENIORITIES.index(_guess) if _guess else 2,
                       help="Pre-filled from your resume (job dates, or fresher signals). Change it if wrong.")
    countries = ["(any)"] + q("SELECT DISTINCT country FROM core.jobs WHERE country IS NOT NULL ORDER BY 1")["country"].tolist()
    country = c3.selectbox("Country", countries)
    if text.strip():
        skills = skill_picker(text, "match")
        with st.expander("Ranking weights (defaults are an untuned prior — see reports/ranking_evaluation.md)"):
            ws = st.slider("semantic", 0.0, 1.0, DEFAULT_WEIGHTS["semantic"])
            wk = st.slider("skills", 0.0, 1.0, DEFAULT_WEIGHTS["skills"])
            wr = st.slider("role", 0.0, 1.0, DEFAULT_WEIGHTS["role"])
        cand = Candidate(text=clean_profile_text(text), target_role=None if target == "(any)" else target,
                         seniority=sen, skills=set(skills), country=None if country == "(any)" else country)
        res = matcher().rank(cand, k=20, weights={"semantic": ws, "skills": wk, "role": wr})
        for r in res.itertuples():
            with st.container(border=True):
                st.markdown(f"**{r.title}** · {r.company} · {r.location}  \n"
                            f"`{r.role_family}` · `{r.seniority}` · `{r.job_type}` — **score {r.score:.2f}**")
                same = getattr(r, "n_same_text", 1)
                st.caption(f"semantic {r.semantic:.2f} · skill coverage {r.skills:.0%} · role fit {r.role:.2f}"
                           + (f" · same description posted {same - 1} more time(s)" if same > 1 else ""))
                st.write("You have: " + (", ".join(r.matched_skills[:10]) or "—"))
                st.write("Missing: " + (", ".join(r.missing_skills[:10]) or "—"))

with tab_gap:
    text2 = profile_input("gap")
    c1, c2 = st.columns(2)
    role2 = c1.selectbox("Target role", roles, key="gaprole")
    from jmi.ranking.advisor import career_stage as _cs
    from jmi.ranking.advisor import estimate_years as _ey
    _g2 = _cs(text2, _ey(text2)) if text2.strip() else None
    sen2 = c2.selectbox("Target seniority", SENIORITIES, index=SENIORITIES.index(_g2) if _g2 else 2, key="gapsen")
    if text2.strip():
        items = skill_gap(clean_profile_text(text2), role2, sen2)
        df = pd.DataFrame([i.__dict__ for i in items])
        counts = df["status"].value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("Matched", int(counts.get("Matched", 0)))
        m2.metric("Partial evidence", int(counts.get("Partial", 0)))
        m3.metric("Not evidenced", int(counts.get("Not evidenced", 0)))
        for it in items:
            st.markdown(f"**{it.skill}** — {it.status} · asked in {it.importance:.0f}% of postings  \n"
                        f"<small>{it.evidence}</small>", unsafe_allow_html=True)
        st.subheader("Suggested learning order")
        rm = learning_roadmap(items, role2)
        st.dataframe(rm.astype(object).where(rm.notna(), "—") if len(rm) else rm, width="stretch", hide_index=True)
        st.caption("'Not evidenced' means the text you submitted doesn't show it — not that you lack the skill.")
