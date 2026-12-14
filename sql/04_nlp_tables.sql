
CREATE TABLE IF NOT EXISTS nlp.model_runs (
    run_id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    task           TEXT NOT NULL,
    model_name     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    params         JSONB,
    metrics        JSONB,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS nlp.skill_mentions (
    job_id         BIGINT NOT NULL REFERENCES core.jobs(job_id) ON DELETE CASCADE,
    start_char     INTEGER NOT NULL,
    end_char       INTEGER NOT NULL,
    mention_text   TEXT NOT NULL,
    skill_id       BIGINT REFERENCES core.skills(skill_id),
    model_name     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    score          REAL,
    PRIMARY KEY (job_id, start_char, end_char, model_name, model_version)
);

CREATE TABLE IF NOT EXISTS nlp.job_embeddings (
    job_id      BIGINT NOT NULL REFERENCES core.jobs(job_id) ON DELETE CASCADE,
    model_name  TEXT   NOT NULL,
    dim         INTEGER NOT NULL,
    vector      REAL[] NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (job_id, model_name)
);
