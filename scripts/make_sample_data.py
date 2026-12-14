"""Generate a SYNTHETIC dataset with the same file names and columns as the Kaggle
"1.3M LinkedIn Jobs & Skills (2024)" dataset.

WHY THIS EXISTS
---------------
* Lets you (and CI, and reviewers) run the whole pipeline in ~1 minute without the 5 GB download.
* Deliberately injects the same kinds of mess the real data has: duplicate links, missing
  summaries, orphan skill rows, inconsistent casing, alias spellings, skills listed but never
  mentioned in the text (and vice versa).
* Because we generate the text, we know exactly where every skill is mentioned, so we also write
  a small *synthetic* gold file for smoke-testing the NLP evaluation code.

THIS IS NOT REAL DATA. Never report numbers computed on it as market insights.
For the real project, download the Kaggle files into data/raw/ and skip this script.

Usage:  python scripts/make_sample_data.py --n 8000 --out data/raw
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROLE_SKILLS = {
    "Data Analyst": (
        ["Data Analyst", "Senior Data Analyst", "Junior Data Analyst", "Data Analyst II", "Marketing Analyst",
         "Product Analyst", "Business Analyst - Data", "Lead Data Analyst"],
        {"SQL": .85, "Excel": .7, "Tableau": .45, "Power BI": .45, "Python": .5, "Data Visualization": .5,
         "Statistics": .35, "Communication skills": .6, "Data Analysis": .7, "A/B testing": .15,
         "Stakeholder management": .3, "R": .15, "Looker": .1, "Attention to detail": .35, "Data cleaning": .3},
    ),
    "Data Scientist": (
        ["Data Scientist", "Senior Data Scientist", "Data Scientist, Machine Learning", "Lead Data Scientist",
         "Applied Scientist", "Junior Data Scientist", "Principal Data Scientist"],
        {"Python": .92, "SQL": .75, "Machine learning": .85, "Statistics": .7, "Scikit-learn": .4, "Pandas": .45,
         "Deep learning": .35, "PyTorch": .25, "TensorFlow": .25, "A/B testing": .3, "NLP": .2, "R": .3,
         "Spark": .2, "AWS": .25, "Communication": .5, "Predictive modeling": .3, "Feature engineering": .2,
         "Time series": .15, "Large language models": .12, "Git": .2},
    ),
    "ML Engineer": (
        ["Machine Learning Engineer", "Senior Machine Learning Engineer", "ML Engineer", "MLOps Engineer",
         "AI Engineer", "Staff Machine Learning Engineer", "NLP Engineer"],
        {"Python": .95, "PyTorch": .55, "TensorFlow": .4, "Machine learning": .85, "Deep learning": .6, "Docker": .5,
         "Kubernetes": .4, "AWS": .45, "MLOps": .45, "SQL": .4, "Git": .4, "CI/CD": .3, "NLP": .3,
         "Large language models": .3, "Hugging Face": .2, "Spark": .2, "REST APIs": .3, "Linux": .25,
         "Computer vision": .15, "GCP": .15},
    ),
    "Data Engineer": (
        ["Data Engineer", "Senior Data Engineer", "Big Data Engineer", "Data Engineer II", "Lead Data Engineer",
         "ETL Developer", "Azure Data Engineer"],
        {"SQL": .92, "Python": .85, "Spark": .6, "Airflow": .45, "AWS": .5, "Azure": .3, "Kafka": .3, "ETL": .7,
         "Snowflake": .35, "dbt": .25, "Data modeling": .45, "Data warehousing": .4, "Docker": .25, "Scala": .2,
         "Databricks": .25, "BigQuery": .15, "Git": .3, "Hadoop": .15, "Redshift": .15},
    ),
    "BI Analyst": (
        ["Business Intelligence Analyst", "BI Developer", "Power BI Developer", "Senior BI Analyst",
         "Reporting Analyst", "Tableau Developer"],
        {"SQL": .85, "Power BI": .6, "Tableau": .5, "Excel": .6, "Data visualization": .6, "Business intelligence": .5,
         "Data modeling": .3, "DAX": .2, "Communication": .45, "Data warehousing": .25, "Stakeholder management": .3},
    ),
}

OTHER_ROLES = {
    "Registered Nurse": ["Patient care", "BLS", "Communication", "Electronic Health Records", "Teamwork"],
    "Sales Associate": ["Customer service", "Communication", "Cash handling", "Teamwork", "Sales"],
    "Software Engineer": ["Java", "JavaScript", "Git", "REST APIs", "Docker", "SQL", "Problem solving"],
    "Accountant": ["Excel", "GAAP", "Accounts payable", "QuickBooks", "Attention to detail"],
    "Warehouse Associate": ["Forklift", "Inventory management", "Teamwork", "Safety"],
    "Store Manager": ["Leadership", "Customer service", "Inventory management", "Scheduling"],
}

TEXT_VARIANTS = {
    "Machine learning": ["machine learning", "ML", "machine-learning"],
    "Python": ["Python", "Python 3", "python"],
    "Spark": ["Spark", "PySpark", "Apache Spark"],
    "Power BI": ["Power BI", "PowerBI"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "Large language models": ["LLMs", "large language models", "GenAI"],
    "A/B testing": ["A/B testing", "experimentation"],
    "Data visualization": ["data visualization", "dashboards"],
    "Data Visualization": ["data visualization", "dashboards"],
    "Communication skills": ["communication skills", "strong communication"],
    "Kubernetes": ["Kubernetes", "K8s"],
    "Hugging Face": ["Hugging Face", "HuggingFace"],
    "Airflow": ["Airflow", "Apache Airflow"],
    "ETL": ["ETL", "data pipelines"],
}

SENTENCES = [
    "We are looking for someone with hands-on experience in {a} and {b}.",
    "You will use {a} every day to deliver insights to the business.",
    "Strong knowledge of {a} is required; experience with {b} is a plus.",
    "The ideal candidate has worked with {a}, {b} and {c}.",
    "Proficiency in {a} and familiarity with {b}.",
    "Experience building solutions using {a}.",
]
REFUSAL = ("I'm unable to extract the requested data from the provided context because it does not contain any "
           "information about technical skills frameworks languages softwares concepts and requirements")
TRAILER = "\r\nShow more\r\nShow less"
BOILERPLATE = [
    "We are an equal opportunity employer and value diversity at our company. We do not discriminate on the basis of "
    "race, religion, color, national origin, gender, sexual orientation, age, marital status, veteran status, or "
    "disability status.",
    "Benefits\r\nMedical, Dental and Vision Plans\r\n401K Savings Plans\r\nPaid time off\r\nEmployee discounts",
    "This job description is not designed to cover or contain a comprehensive listing of activities, duties or "
    "responsibilities that are required of the employee for this job. Duties may change at any time with or without notice.",
]
CONTACTS = ["Questions? Email careers.team@example.com.", "Call our recruiter at (512) 555-0143 to learn more.",
            "Pay: $68,000 - $77,000 annually.", "Competitive Weekly Pay\r\n$16.25 - $16.50 / hour"]

FILLER = [
    "Our company is an equal opportunity employer.",
    "This is a full-time position with competitive benefits.",
    "Join a fast-growing team that values curiosity and ownership.",
    "You will collaborate with cross-functional partners across the organization.",
    "Bachelor's degree in a quantitative field or equivalent experience.",
    "We offer flexible working hours and a learning budget.",
]
COMPANIES = ["Acme Analytics", "Globex", "Initech", "Umbrella Health", "Stark Industries", "Wayne Enterprises",
             "Hooli", "Vandelay Industries", "Soylent Corp", "Wonka Labs", "Cyberdyne", "Tyrell Corp"]
LOCATIONS = [("New York, NY", "New York", "United States"), ("San Francisco, CA", "San Francisco", "United States"),
             ("Austin, TX", "Austin", "United States"), ("Chicago, IL", "Chicago", "United States"),
             ("London, England, United Kingdom", "London", "United Kingdom"),
             ("Toronto, ON, Canada", "Toronto", "Canada"), ("Sydney, NSW, Australia", "Sydney", "Australia")]


def make_summary(rng: random.Random, skills: list[str]) -> tuple[str, list[dict]]:
    """Build summary text and return the exact character spans of every skill mention."""
    mentioned = [s for s in skills if rng.random() < 0.8]
    if rng.random() < 0.3:
        mentioned.append(rng.choice(["Git", "Docker", "Excel", "Statistics", "Communication"]))
    rng.shuffle(mentioned)
    parts: list[str] = [rng.choice(FILLER)]
    spans: list[dict] = []
    i = 0
    while i < len(mentioned):
        tpl = rng.choice(SENTENCES)
        n_slots = tpl.count("{")
        chunk = mentioned[i:i + n_slots]
        if len(chunk) < n_slots:
            tpl = "Experience building solutions using {a}." if len(chunk) == 1 else "Proficiency in {a} and familiarity with {b}."
            n_slots = len(chunk)
        surfaces = [rng.choice(TEXT_VARIANTS.get(s, [s])) for s in chunk]
        prefix_len = sum(len(p) + 1 for p in parts)
        sent = tpl
        for key, surf, skill in zip("abc", surfaces, chunk):
            pos = sent.index("{" + key + "}")
            sent = sent[:pos] + surf + sent[pos + 3:]
            spans.append({"start": prefix_len + pos, "end": prefix_len + pos + len(surf), "text": surf, "skill": skill})
        parts.append(sent)
        i += n_slots
        if rng.random() < 0.4:
            parts.append(rng.choice(FILLER))
    text = " ".join(parts)
    spans = [s for s in spans if text[s["start"]:s["end"]] == s["text"]]
    return text, spans


def main(n: int, out: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    postings, skills_rows, summaries, gold = [], [], [], []
    last_text: dict[str, str] = {}
    base = datetime(2024, 1, 12)
    for k in range(n):
        link = f"https://www.linkedin.com/jobs/view/synthetic-{100000 + k}"
        if rng.random() < 0.7:
            family = rng.choice(list(ROLE_SKILLS))
            titles, dist = ROLE_SKILLS[family]
            title = rng.choice(titles)
            skills = [s for s, p in dist.items() if rng.random() < p] or [max(dist, key=dist.get)]
            if rng.random() < 0.3:
                skills.append(rng.choice(["Bachelor's degree", "Remote work", "Healthcare", "Finance"]))
        else:
            title = rng.choice(list(OTHER_ROLES))
            skills = rng.sample(OTHER_ROLES[title], k=min(3, len(OTHER_ROLES[title])))
        loc, city, country = rng.choice(LOCATIONS)
        company = rng.choice(COMPANIES)
        if rng.random() < 0.05:
            company = "  " + company.upper() + " "
        level = "Mid senior" if any(w in title for w in ("Senior", "Lead", "Staff", "Principal")) else "Associate"
        day = (base + timedelta(days=rng.randint(0, 9))).date()
        first_seen = day.isoformat() if rng.random() > 0.01 else f"{day.month}/{day.day}/{day.year}"
        postings.append({
            "job_link": link, "last_processed_time": f"{first_seen} 10:00:00.000000+00",
            "got_summary": "t", "got_ner": "t", "is_being_worked": "f",
            "job_title": title if rng.random() > 0.002 else "", "company": company, "job_location": loc,
            "first_seen": first_seen, "search_city": city, "search_country": country,
            "search_position": title, "job_level": level, "job_type": rng.choice(["Onsite", "Hybrid", "Remote"]),
        })
        surface = [s if rng.random() > 0.15 else s.lower() for s in skills]
        if rng.random() > 0.02:
            skills_rows.append({"job_link": link, "job_skills": REFUSAL if rng.random() < 0.01 else ", ".join(surface)})
        if rng.random() > 0.03:
            fam_key = title if title in OTHER_ROLES else family
            if fam_key in last_text and rng.random() < 0.09:
                summaries.append({"job_link": link, "job_summary": last_text[fam_key]})
                continue
            text, spans = make_summary(rng, skills)
            if len(gold) < 300 and rng.random() < 0.08:
                gold.append({"job_link": link, "text": text, "spans": spans})
            extra = rng.sample(BOILERPLATE, k=rng.randint(1, 3))
            if rng.random() < 0.15:
                extra.append(rng.choice(CONTACTS))
            raw = text + "\r\n" + "\r\n".join(extra) + TRAILER
            if rng.random() < 0.03:
                raw = raw.replace(" ", "\u202f", 1)
            summaries.append({"job_link": link, "job_summary": raw})
            last_text[fam_key] = raw

    postings += rng.sample(postings, k=max(1, n // 100))
    skills_rows.append({"job_link": "https://www.linkedin.com/jobs/view/orphan-1", "job_skills": "Python, SQL"})

    pd.DataFrame(postings).to_csv(out / "linkedin_job_postings.csv", index=False)
    pd.DataFrame(skills_rows).to_csv(out / "job_skills.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "job_summary.csv", index=False)
    gold_path = out.parent / "annotations" / "synthetic_gold.jsonl"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    with gold_path.open("w", encoding="utf-8") as f:
        for g in gold:
            f.write(json.dumps(g) + "\n")
    print(f"Wrote {len(postings)} postings, {len(skills_rows)} skill rows, {len(summaries)} summaries, "
          f"{len(gold)} synthetic-gold docs -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.n, a.out, a.seed)
