<div align="center">

# AI Job Market Intelligence & Resume Skill-Gap Engine

**Upload a resume. Get the data roles you can apply for, the real openings that fit, and the skills to add, grounded in 7,980 LinkedIn job postings.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Data%20Warehouse-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-89%20passing-2EA44F)

[Overview](#overview) · [Architecture](#architecture) · [NLP components](#nlp-components) · [Results](#results) · [Getting started](#getting-started) 

</div>

---

## Overview

Job seekers rarely know how their resume compares with what employers actually post. This project answers three questions from a resume, using real market data rather than generic advice:

| Question | What the system returns |
| --- | --- |
| **Which roles can I apply for?** | Every data role scored on the evidence in the resume: Strong fit, Possible fit or Stretch |
| **Which openings fit me?** | Real postings, de-duplicated and ranked, with the skills you have and the ones you lack for each |
| **What should I add to my resume?** | Keywords your experience shows but never names, skills your best openings ask for, and skills to learn in priority order |

It also includes a market dashboard (skill demand per role with 95% confidence intervals, role comparisons, skill co-occurrence) and a skill-gap view with a learning roadmap.

**Design principle: neural at inference, rules only offline.** Every step that interprets language in the running app is a neural model. Rule-based systems are used only to create weak training labels and as evaluation baselines, and an automated architecture test fails if any rule is called while a resume is processed.

<!-- Add screenshots after publishing, e.g.:
<p align="center"><img src="docs/images/resume_advisor.png" width="85%" alt="Resume advisor tab"></p>
-->

## Architecture

```mermaid
flowchart LR
    subgraph OFF["Offline: built once"]
        A["LinkedIn postings<br/>1.3M rows (Kaggle 2024)"] -->|load, clean, de-duplicate| B[("PostgreSQL<br/>raw → core → nlp → analytics")]
        R["Rules<br/>weak labels + baselines"] -.-> T["Training + calibration"]
        B -->|posting texts| T
        T --> M["Neural models<br/>JobBERT NER · title classifier<br/>few-shot classifiers · BERT NER"]
        M -->|tag skills and titles| B
    end
    subgraph ON["Online: each resume, in memory"]
        U["Resume<br/>PDF · DOCX · TXT"] --> P["Redact names<br/>BERT NER"] --> S["Read structure<br/>sections · bullets · stage"] --> K["Find skills<br/>JobBERT + semantic evidence"] --> V["Advise<br/>roles · openings · what to add"]
    end
    M --> K
    B --> V
```

- **Data layer:** chunked, idempotent loads into a layered PostgreSQL schema; market statistics are computed over distinct job descriptions, since 22% of postings repeat another's text.
- **Model layer:** a fine-tuned transformer for skill extraction, sentence-embedding classifiers, and thresholds calibrated on labelled data.
- **Application layer:** a Streamlit app with four tabs (Resume advisor, Market, Job matcher, Skill gap) and a FastAPI service. Resumes are processed in memory and never stored.

## NLP components

| Task | Model | How it was trained |
| --- | --- | --- |
| Skill extraction | **JobBERT** (`jjzha/jobbert-base-cased`) fine-tuned for BIO token classification | Weak supervision: 5,444 job descriptions labelled by matching LinkedIn's skill lists in the text |
| Skill normalization | `all-MiniLM-L6-v2` nearest-neighbour search over the skill taxonomy | Pre-trained embeddings, similarity threshold 0.80 |
| Job title → role and seniority | Sentence embeddings + logistic regression | 15,231 titles with weak labels |
| Job-text cleaning | Few-shot prototype classifier per sentence | Seed examples; removes benefits, legal and company boilerplate |
| Resume structure | Few-shot classifiers with sequence smoothing | Sections, achievement vs duty bullets, fresher vs experienced |
| Skills shown but never named | Sentence-to-skill semantic similarity | Threshold calibrated on 1,082 labelled sentence pairs |
| Privacy | `dslim/bert-base-NER` | Pre-trained; removes names before analysis |

<details>
<summary><b>Design decisions worth noting</b></summary>

<br>

- **Named tools are never inferred.** Semantic evidence may infer concepts (ETL, data modeling) from what a sentence describes, but never tools: describing a database is not evidence of knowing Snowflake.
- **Summary sentences give weak evidence only.** Strong "add the keyword" advice requires a project, work or leadership sentence.
- **Low-confidence skills are confirmed by the user.** Predictions at or above 0.80 confidence are pre-selected; the rest are offered for confirmation.
- **A feature was removed on evidence.** Similar-tool hints ("quick to learn, similar to what you know") never reached 60% precision in calibration, so they are disabled rather than shown inaccurately.

</details>

## Results

All results come from real data, run on a laptop CPU.

| Component | Result | Evaluated on |
| --- | --- | --- |
| Title classifier | **0.92 macro-F1** | 124 hand-labelled titles excluded from training |
| Semantic skill evidence | **81.5% precision** (37.5% recall) | 541 positive and 541 negative sentence pairs |
| JobBERT on skills outside the dictionary's vocabulary | **67% recall** vs 19% for the dictionary baseline | 300 spans in a 100-document silver standard |
| JobBERT skill extraction, overall | 0.77 skill-level F1 vs 0.91 for the dictionary baseline | 100-document silver standard |

<details>
<summary><b>How to read the skill-extraction numbers</b></summary>

<br>

The skill test set contains only job descriptions the model never saw during training. It was pre-labelled by a script that applies the annotation guidelines to the dictionary's output, then reviewed in Label Studio, so it is a **silver standard that favours the dictionary baseline**. On skills the dictionary already knows, the curated dictionary remains more accurate. The fine-tuned model's value is generalisation: it recovers two thirds of the skills the dictionary cannot find by design. Full analysis: [`reports/nlp_evaluation.md`](reports/nlp_evaluation.md).

</details>

<details>
<summary><b>Dataset at a glance</b></summary>

<br>

| Property | Value |
| --- | --- |
| Source | *1.3M LinkedIn Jobs & Skills (2024)*, Kaggle |
| Data-role postings selected | 7,980 across 6 role families |
| Distinct descriptions | 6,260 (22% of postings are exact copies) |
| Collection window | 6 days, January 2024 |
| Skill links | 194,883 from LinkedIn's lists + 97,522 extracted by JobBERT |

Role families: Data Analyst, BI Analyst, Data Scientist, Data Engineer, ML Engineer, Analytics Engineer. See [`docs/DATASHEET.md`](docs/DATASHEET.md).

</details>

## Getting started

**Requirements:** Python 3.10+, PostgreSQL, about 2 GB of disk for models. A GPU is optional; every step was run on CPU.

```bash
git clone https://github.com/realpriyanshutiwari/Job_Market_Intelligence.git
cd Job_Market_Intelligence
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env                 # Windows: copy .env.example .env  (set DATABASE_URL)
```

Download the Kaggle dataset into `data/raw/` (see [`docs/00_setup.md`](docs/00_setup.md)), then build the data and models:

<details>
<summary><b>Full pipeline, step by step</b></summary>

<br>

```bash
# 1. Data
python -m jmi.ingestion.audit
python -m jmi.ingestion.load_raw

# 2. Models (JobBERT fine-tuning takes several hours on CPU)
python -m jmi.nlp.weak_labels --limit 6000
python -m jmi.nlp.ner train --base jjzha/jobbert-base-cased --out models/ner-skill --epochs 2 --max-length 128 --batch 16 --limit 3000
python -m jmi.nlp.extract_jobs --system ner
python -m jmi.nlp.title_classifier train

# 3. Analytics and calibration
python -m jmi.cleaning.transform
python -m jmi.analytics
python -m jmi.nlp.segment jobs
python -m jmi.nlp.semantic_evidence calibrate
python -m jmi.nlp.embeddings

# 4. Check that every model loads
python scripts/check_nlp.py
```

On macOS or Linux, the same steps are available as `make` targets (`make help`).

</details>

**Run the app:**

```bash
streamlit run src/jmi/app/streamlit_app.py    # http://localhost:8501
```

**Or get the advice from the command line:**

```bash
python -m jmi.ranking.advisor path/to/resume.pdf
```

**Run the tests** (offline, with stand-in models):

```bash
python -m pytest -q
```

<details>
<summary><b>Repository structure</b></summary>

<br>

```
config/          skill taxonomy, title rules, few-shot prototypes
sql/             schema, transforms, analytics and data-quality checks
src/jmi/
  ingestion/     audit, subset selection, chunked loading
  cleaning/      text cleaning, transforms, title evaluation
  skills/        skill taxonomy and inference helpers
  nlp/           NER training, weak labels, embeddings, classifiers, evaluation
  ranking/       job matcher, skill gap, resume advisor
  baselines/     rule-based systems, used only for training labels and comparison
  app/           Streamlit app, FastAPI service, resume parsing and redaction
tests/           89 tests, including the neural-only architecture test
reports/         generated evaluation and market reports
docs/            phase-by-phase build guide and datasheet
```

</details>

## Acknowledgements

- Dataset: *1.3M LinkedIn Jobs & Skills (2024)* by asaniczka on Kaggle. Check its license before redistributing the data.
- JobBERT: Zhang et al., *SkillSpan: Hard and Soft Skill Extraction from English Job Postings*, NAACL 2022.
- Sentence-Transformers (`all-MiniLM-L6-v2`), `dslim/bert-base-NER`, Hugging Face Transformers, Label Studio.
