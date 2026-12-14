
CREATE TABLE IF NOT EXISTS core.companies (
    company_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name_clean    TEXT NOT NULL UNIQUE,
    name_display  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS core.title_map (
    title_clean   TEXT PRIMARY KEY,
    role_family   TEXT NOT NULL,
    seniority     TEXT
);
ALTER TABLE core.title_map ADD COLUMN IF NOT EXISTS method TEXT;

CREATE TABLE IF NOT EXISTS core.jobs (
    job_id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_job_link   TEXT NOT NULL UNIQUE,
    title_raw         TEXT,
    title_clean       TEXT,
    role_family       TEXT NOT NULL DEFAULT 'Other',
    seniority         TEXT NOT NULL DEFAULT 'Mid',
    company_id        BIGINT REFERENCES core.companies(company_id),
    location_raw      TEXT,
    city              TEXT,
    country           TEXT,
    job_level         TEXT,
    job_type          TEXT,
    first_seen        DATE,
    has_summary       BOOLEAN NOT NULL DEFAULT FALSE,
    has_skills        BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_jobs_role    ON core.jobs (role_family, seniority);
CREATE INDEX IF NOT EXISTS ix_jobs_country ON core.jobs (country);

CREATE TABLE IF NOT EXISTS core.skills (
    skill_id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    canonical_name  TEXT NOT NULL UNIQUE,
    category        TEXT NOT NULL DEFAULT 'uncategorized',
    in_taxonomy     BOOLEAN NOT NULL DEFAULT FALSE,
    effort_weeks    REAL
);

CREATE TABLE IF NOT EXISTS core.skill_aliases (
    alias     TEXT PRIMARY KEY,
    skill_id  BIGINT NOT NULL REFERENCES core.skills(skill_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS core.skill_prerequisites (
    skill_id         BIGINT NOT NULL REFERENCES core.skills(skill_id) ON DELETE CASCADE,
    prereq_skill_id  BIGINT NOT NULL REFERENCES core.skills(skill_id) ON DELETE CASCADE,
    PRIMARY KEY (skill_id, prereq_skill_id)
);

CREATE TABLE IF NOT EXISTS core.job_skills (
    job_id       BIGINT NOT NULL REFERENCES core.jobs(job_id) ON DELETE CASCADE,
    skill_id     BIGINT NOT NULL REFERENCES core.skills(skill_id) ON DELETE CASCADE,
    source       TEXT   NOT NULL,
    raw_mention  TEXT,
    confidence   REAL   NOT NULL DEFAULT 1.0,
    PRIMARY KEY (job_id, skill_id, source)
);
CREATE INDEX IF NOT EXISTS ix_job_skills_skill ON core.job_skills (skill_id, source);

CREATE TABLE IF NOT EXISTS core.job_descriptions (
    job_id        BIGINT PRIMARY KEY REFERENCES core.jobs(job_id) ON DELETE CASCADE,
    summary_text  TEXT NOT NULL,
    cleaned_text  TEXT NOT NULL,
    char_length   INTEGER NOT NULL
);
ALTER TABLE core.job_descriptions ADD COLUMN IF NOT EXISTS text_hash TEXT;
CREATE INDEX IF NOT EXISTS ix_desc_text_hash ON core.job_descriptions (text_hash);
ALTER TABLE core.job_descriptions ADD COLUMN IF NOT EXISTS focus_text TEXT;
ALTER TABLE core.job_descriptions ADD COLUMN IF NOT EXISTS boilerplate_share REAL;

CREATE OR REPLACE FUNCTION core.skills_junk_pattern() RETURNS TEXT LANGUAGE sql IMMUTABLE AS $$
    SELECT '(unable to (extract|identify|determine|provide)|provided (context|text|job description)'
        || '|does not (contain|include|mention) (any|the|specific)|as an ai|i(''| a)m sorry|cannot (extract|identify)'
        || '|no (specific |technical )?skills (were |are )?(found|mentioned|listed))'
$$;

CREATE OR REPLACE FUNCTION core.clean_summary(t TEXT) RETURNS TEXT LANGUAGE sql IMMUTABLE AS $$
    SELECT trim(regexp_replace(
             regexp_replace(
               regexp_replace(
                 regexp_replace(
                   regexp_replace(
                     regexp_replace(coalesce(t, ''), '\s*Show more\s*Show less\s*$', ''),
                   '[\u00A0\u202F\u2007\u2009\u200B\uFEFF]', ' ', 'g'),
                 '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+', '[email]', 'g'),
               '\(?\m\d{3}\)?[ .-]\d{3}[ .-]\d{4}\M', '[phone]', 'g'),
             '\+\d{1,3}[ .-]?\d[\d .-]{7,}\d', '[phone]', 'g'),
           '\s+', ' ', 'g'))
$$;
