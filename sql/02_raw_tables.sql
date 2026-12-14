
CREATE TABLE IF NOT EXISTS raw.linkedin_job_postings_raw (
    job_link             TEXT,
    last_processed_time  TEXT,
    got_summary          TEXT,
    got_ner              TEXT,
    is_being_worked      TEXT,
    job_title            TEXT,
    company              TEXT,
    job_location         TEXT,
    first_seen           TEXT,
    search_city          TEXT,
    search_country       TEXT,
    search_position      TEXT,
    job_level            TEXT,
    job_type             TEXT,
    _source_row          BIGINT,
    _loaded_at           TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.job_skills_raw (
    job_link     TEXT,
    job_skills   TEXT,
    _source_row  BIGINT,
    _loaded_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.job_summary_raw (
    job_link     TEXT,
    job_summary  TEXT,
    _source_row  BIGINT,
    _loaded_at   TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_raw_postings_link ON raw.linkedin_job_postings_raw (job_link);
CREATE INDEX IF NOT EXISTS ix_raw_skills_link   ON raw.job_skills_raw (job_link);
CREATE INDEX IF NOT EXISTS ix_raw_summary_link  ON raw.job_summary_raw (job_link);
