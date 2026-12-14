# One entry point per phase. `make help` lists them.
# On Windows without make, run the python commands shown on each line directly.
PY ?= python

.PHONY: help setup db sample export-subset audit subset eval-titles label-titles load transform analytics weak-labels train-ner train-ner-tiny \
        extract evaluate-nlp evaluate-nlp-smoke segment calibrate-evidence eval-normalizer nlp-status embeddings compare-embeddings compare-gemini advise rank-pool rank-eval rank-silver app api test pipeline smoke

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ —/'

setup:           ## Phase 0: install dependencies + this package in editable mode
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

db:              ## Phase 0: start PostgreSQL 16 in Docker
	docker compose up -d db

sample:          ## (optional) create a synthetic dataset instead of downloading Kaggle
	$(PY) scripts/make_sample_data.py --n 8000 --out data/raw

export-subset:   ## share/upload: consistent 20K data-role subset of all 3 files -> data/subset_20000.zip
	$(PY) scripts/export_subset.py --raw-dir data/raw --n 20000

audit:           ## Phase 1: data-quality report -> reports/data_quality.md
	$(PY) -m jmi.ingestion.audit

subset:          ## Phase 1: reproducible in-scope subset -> data/processed/subset_links.csv
	$(PY) -m jmi.ingestion.select_subset --target 40000

load:            ## Phase 2: CSV -> raw.* (COPY, chunked)
	$(PY) -m jmi.ingestion.load_raw

transform:       ## Phase 2: raw -> core.* (idempotent upsert)
	$(PY) -m jmi.cleaning.transform

analytics:       ## Phase 3: core -> analytics.* + quality checks + reports/market_snapshot.md
	$(PY) -m jmi.analytics

eval-titles:     ## Phase 1/4: title -> role classifier: macro-F1, confusion matrix -> reports/
	$(PY) -m jmi.cleaning.evaluate_titles evaluate

label-titles:    ## Phase 1/4: sample REAL titles for you to label (data/annotations/title_labels_TODO.csv)
	$(PY) -m jmi.cleaning.evaluate_titles export --n 300

weak-labels:     ## Phase 4: weak NER labels from LinkedIn skill lists
	$(PY) -m jmi.nlp.weak_labels --limit 20000

train-ner:       ## Phase 4: fine-tune JobBERT for skill extraction (GPU recommended), then tag all job texts with it
	$(PY) -m jmi.nlp.ner train --out models/ner-skill
	$(PY) -m jmi.nlp.extract_jobs --system ner --model models/ner-skill

train-ner-tiny:  ## Phase 4: offline smoke-test model (no internet, CPU, ~1 min)
	$(PY) scripts/make_tiny_base_model.py --out models/tiny-bert-base
	$(PY) -m jmi.nlp.ner train --base models/tiny-bert-base --out models/ner-tiny --epochs 6 --lr 1e-3 --batch 32 --max-length 128 --limit 3000

extract:         ## Phase 4: tag all job summaries with the trained NER model -> nlp.skill_mentions, core.job_skills
	$(PY) -m jmi.nlp.extract_jobs --system ner

extract-baseline: ## Phase 4: (comparison only) regex dictionary over all summaries
	$(PY) -m jmi.nlp.extract_jobs --system baseline

train-titles:    ## Phase 4: neural title classifier (embeddings + LR on weak labels) -> models/title_classifier.joblib
	$(PY) -m jmi.nlp.title_classifier train

evaluate-nlp:    ## Phase 4: baseline vs neural on GOLD annotations -> reports/nlp_evaluation.md
	$(PY) -m jmi.nlp.evaluate --gold data/annotations/gold.jsonl --ner models/ner-skill

evaluate-nlp-smoke: ## Phase 4: same evaluation on SYNTHETIC gold with the tiny model (code check only)
	$(PY) -m jmi.nlp.evaluate --gold data/annotations/synthetic_gold.jsonl --ner models/ner-tiny

segment:         ## Phase 4: neural boilerplate filter on job summaries -> core.job_descriptions.focus_text
	$(PY) -m jmi.nlp.segment jobs

calibrate-evidence: ## Phase 4: calibrate the neural skill-evidence threshold on job postings -> models/
	$(PY) -m jmi.nlp.semantic_evidence calibrate

eval-normalizer: ## Phase 4: exact vs spelling vs meaning (neural) skill normalization -> reports/
	$(PY) -m jmi.nlp.evaluate_normalizer

nlp-status:      ## show which neural models are loaded or missing
	$(PY) -m jmi.nlp.encoder

embeddings:      ## Phase 4: embed job summaries -> nlp.job_embeddings + .npy
	$(PY) -m jmi.nlp.embeddings

compare-embeddings: ## Phase 5: compare free local embedding models on your judgments -> reports/
	$(PY) -m jmi.nlp.compare_embeddings

compare-gemini:  ## Phase 5: add Gemini (cloud API) to the comparison; needs GEMINI_API_KEY
	GEMINI_SEND_PROFILES=true $(PY) -m jmi.nlp.compare_embeddings --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 gemini-embedding-2

rank-pool:       ## Phase 5: create pooled candidate-job pairs for you to judge
	$(PY) -m jmi.ranking.evaluate_ranking pool

rank-eval:       ## Phase 5: metrics + weight tuning from your judgments
	$(PY) -m jmi.ranking.evaluate_ranking evaluate

rank-silver:     ## Phase 5: smoke test with heuristic judgments (never report these)
	$(PY) -m jmi.ranking.evaluate_ranking silver

advise:          ## main flow from the command line: make advise RESUME=path/to/resume.pdf
	$(PY) -m jmi.ranking.advisor $(RESUME)

app:             ## Phase 6: Streamlit UI
	streamlit run src/jmi/app/streamlit_app.py

api:             ## Phase 6: FastAPI at http://localhost:8000/docs
	uvicorn jmi.app.api:app --reload

test:            ## run the test suite
	$(PY) -m pytest -q

pipeline: audit train-titles subset load transform analytics segment embeddings   ## Phases 1–4 data path (then weak-labels, train-ner, calibrate-evidence)

smoke: sample pipeline weak-labels train-ner-tiny evaluate-nlp-smoke eval-titles rank-silver test   ## full offline run on synthetic data
