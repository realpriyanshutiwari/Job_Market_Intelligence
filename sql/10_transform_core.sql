
-- Raw postings ko clean core tables mein upsert karte hain; repeat run par data duplicate nahi hota.
INSERT INTO core.companies (name_clean, name_display)
SELECT name_clean, MIN(trim(company))
FROM (
    SELECT company, lower(regexp_replace(trim(company), '\s+', ' ', 'g')) AS name_clean
    FROM raw.linkedin_job_postings_raw
    WHERE nullif(trim(company), '') IS NOT NULL
) s
GROUP BY name_clean
ON CONFLICT (name_clean) DO NOTHING;

WITH dedup AS (
    SELECT DISTINCT ON (job_link) *
    FROM raw.linkedin_job_postings_raw
    WHERE nullif(trim(job_link), '') IS NOT NULL
    ORDER BY job_link, _source_row
), prepared AS (
    SELECT d.*,
           lower(regexp_replace(trim(coalesce(d.job_title, '')), '\s+', ' ', 'g')) AS title_clean,
           lower(regexp_replace(trim(d.company), '\s+', ' ', 'g'))                AS company_clean
    FROM dedup d
)
INSERT INTO core.jobs (source_job_link, title_raw, title_clean, role_family, seniority, company_id,
                       location_raw, city, country, job_level, job_type, first_seen)
SELECT p.job_link,
       p.job_title,
       nullif(p.title_clean, ''),
       coalesce(tm.role_family, 'Other'),
       coalesce(tm.seniority, CASE WHEN lower(trim(p.job_level)) = 'associate' THEN 'Junior' ELSE 'Mid' END),
       c.company_id,
       p.job_location,
       nullif(trim(p.search_city), ''),
       nullif(trim(p.search_country), ''),
       nullif(trim(p.job_level), ''),
       nullif(trim(p.job_type), ''),
       CASE WHEN p.first_seen ~ '^\d{4}-\d{2}-\d{2}' THEN substring(p.first_seen, 1, 10)::date
            WHEN p.first_seen ~ '^\d{1,2}/\d{1,2}/\d{4}' THEN to_date(split_part(p.first_seen, ' ', 1), 'MM/DD/YYYY')
       END
FROM prepared p
LEFT JOIN core.title_map tm ON tm.title_clean = p.title_clean
LEFT JOIN core.companies c  ON c.name_clean  = p.company_clean
ON CONFLICT (source_job_link) DO UPDATE SET
    title_raw    = EXCLUDED.title_raw,
    title_clean  = EXCLUDED.title_clean,
    role_family  = EXCLUDED.role_family,
    seniority    = EXCLUDED.seniority,
    company_id   = EXCLUDED.company_id,
    location_raw = EXCLUDED.location_raw,
    city         = EXCLUDED.city,
    country      = EXCLUDED.country,
    job_level    = EXCLUDED.job_level,
    job_type     = EXCLUDED.job_type,
    first_seen   = EXCLUDED.first_seen,
    updated_at   = now();

INSERT INTO core.job_descriptions (job_id, summary_text, cleaned_text, char_length, text_hash)
SELECT j.job_id,
       s.job_summary,
       core.clean_summary(s.job_summary),
       length(s.job_summary),
       md5(lower(core.clean_summary(s.job_summary)))
FROM (
    SELECT DISTINCT ON (job_link) job_link, job_summary
    FROM raw.job_summary_raw
    WHERE nullif(trim(job_summary), '') IS NOT NULL
    ORDER BY job_link, _source_row
) s
JOIN core.jobs j ON j.source_job_link = s.job_link
ON CONFLICT (job_id) DO UPDATE SET
    summary_text = EXCLUDED.summary_text,
    cleaned_text = EXCLUDED.cleaned_text,
    char_length  = EXCLUDED.char_length,
    text_hash    = EXCLUDED.text_hash;

CREATE TEMP TABLE tmp_job_skill_raw ON COMMIT DROP AS
SELECT j.job_id,
       trim(x.raw_skill)                                          AS raw_mention,
       lower(regexp_replace(trim(x.raw_skill), '\s+', ' ', 'g')) AS alias
FROM (
    SELECT DISTINCT ON (job_link) job_link, job_skills
    FROM raw.job_skills_raw
    ORDER BY job_link, _source_row
) s
JOIN core.jobs j ON j.source_job_link = s.job_link
CROSS JOIN LATERAL regexp_split_to_table(coalesce(s.job_skills, ''), ',') AS x(raw_skill)
WHERE trim(x.raw_skill) <> ''
  AND s.job_skills !~* core.skills_junk_pattern()
  AND length(trim(x.raw_skill)) <= 100;

INSERT INTO core.skills (canonical_name)
SELECT DISTINCT t.alias
FROM tmp_job_skill_raw t
WHERE NOT EXISTS (SELECT 1 FROM core.skill_aliases a WHERE a.alias = t.alias)
ON CONFLICT (canonical_name) DO NOTHING;

INSERT INTO core.skill_aliases (alias, skill_id)
SELECT s.canonical_name, s.skill_id
FROM core.skills s
WHERE NOT s.in_taxonomy
ON CONFLICT (alias) DO NOTHING;

DELETE FROM core.job_skills WHERE source = 'linkedin_list';
INSERT INTO core.job_skills (job_id, skill_id, source, raw_mention, confidence)
SELECT DISTINCT ON (t.job_id, a.skill_id) t.job_id, a.skill_id, 'linkedin_list', t.raw_mention, 1.0
FROM tmp_job_skill_raw t
JOIN core.skill_aliases a ON a.alias = t.alias
ORDER BY t.job_id, a.skill_id, t.raw_mention;

DELETE FROM core.skills s
WHERE NOT s.in_taxonomy
  AND NOT EXISTS (SELECT 1 FROM core.job_skills js WHERE js.skill_id = s.skill_id)
  AND NOT EXISTS (SELECT 1 FROM core.skill_aliases a WHERE a.skill_id = s.skill_id AND a.alias <> s.canonical_name);

UPDATE core.jobs j SET
    has_summary = EXISTS (SELECT 1 FROM core.job_descriptions d WHERE d.job_id = j.job_id),
    has_skills  = EXISTS (SELECT 1 FROM core.job_skills s WHERE s.job_id = j.job_id AND s.source = 'linkedin_list');

ANALYZE core.jobs;
ANALYZE core.job_skills;
