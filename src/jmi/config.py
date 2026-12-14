"""Central configuration.

Every script reads settings from here, and this module reads them from environment
variables (optionally loaded from a .env file). Nothing secret is hard-coded.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://jmi:jmi@localhost:5432/jobs")
RAW_DATA_DIR = PROJECT_ROOT / os.getenv("RAW_DATA_DIR", "data/raw")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotations"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SQL_DIR = PROJECT_ROOT / "sql"
CONFIG_DIR = PROJECT_ROOT / "config"

EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
NER_BASE_MODEL = os.getenv("NER_BASE_MODEL", "jjzha/jobbert-base-cased")

POSTINGS_FILE = "linkedin_job_postings.csv"
SKILLS_FILE = "job_skills.csv"
SUMMARY_FILE = "job_summary.csv"
