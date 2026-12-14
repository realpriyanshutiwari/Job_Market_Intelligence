"""Database helpers: one engine, a way to run versioned .sql files, and raw psycopg access for COPY."""
from __future__ import annotations

from pathlib import Path

import psycopg
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from jmi.config import DATABASE_URL

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True, future=True)
    return _engine


def psycopg_dsn() -> str:
    """psycopg wants 'postgresql://', SQLAlchemy wants 'postgresql+psycopg://'."""
    return DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")


def connect_raw() -> psycopg.Connection:
    return psycopg.connect(psycopg_dsn())


def run_sql_file(path: Path) -> None:
    """Execute a whole .sql file in one transaction (all-or-nothing)."""
    sql = Path(path).read_text(encoding="utf-8")
    with connect_raw() as conn:
        conn.execute(sql)
        conn.commit()


def query_df(sql: str, params: dict | None = None):
    import pandas as pd

    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})
