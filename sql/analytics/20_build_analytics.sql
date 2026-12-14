
-- Analytics tables rebuildable rahengi; har run fresh calculations se values regenerate karta hai.
CREATE TEMP TABLE params AS SELECT 30 AS min_cohort, 20 AS min_pair;

CREATE OR REPLACE FUNCTION analytics.wilson_low(k numeric, n numeric, z numeric DEFAULT 1.96)
RETURNS numeric LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN n = 0 THEN NULL ELSE ROUND(100 * (
        (k/n + z*z/(2*n) - z * sqrt((k/n)*(1-k/n)/n + z*z/(4*n*n))) / (1 + z*z/n)), 2) END
$$;
CREATE OR REPLACE FUNCTION analytics.wilson_high(k numeric, n numeric, z numeric DEFAULT 1.96)
RETURNS numeric LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN n = 0 THEN NULL ELSE ROUND(100 * (
        (k/n + z*z/(2*n) + z * sqrt((k/n)*(1-k/n)/n + z*z/(4*n*n))) / (1 + z*z/n)), 2) END
$$;

CREATE OR REPLACE VIEW analytics.jobs_dedup AS
WITH rep AS (
    SELECT DISTINCT ON (text_hash) job_id FROM core.job_descriptions ORDER BY text_hash, job_id
)
SELECT j.* FROM core.jobs j
WHERE j.role_family <> 'Other' AND (NOT j.has_summary OR j.job_id IN (SELECT job_id FROM rep));

DROP TABLE IF EXISTS analytics.role_cohorts;
CREATE TABLE analytics.role_cohorts AS
SELECT j.role_family,
       j.seniority,
       COUNT(*)                                     AS n_jobs,
       COUNT(DISTINCT d.text_hash)                  AS n_unique_descriptions,
       ROUND(100 - 100.0 * COUNT(DISTINCT d.text_hash) / NULLIF(COUNT(d.job_id), 0), 1) AS pct_duplicate_postings,
       COUNT(*) FILTER (WHERE j.has_skills)         AS n_with_skills
FROM core.jobs j
LEFT JOIN core.job_descriptions d USING (job_id)
WHERE j.role_family <> 'Other'
GROUP BY GROUPING SETS ((j.role_family, j.seniority), (j.role_family));

DROP TABLE IF EXISTS analytics.skill_demand;
CREATE TABLE analytics.skill_demand AS
WITH base AS (
    SELECT j.job_id, j.role_family, js.skill_id
    FROM analytics.jobs_dedup j
    JOIN core.job_skills js ON js.job_id = j.job_id AND js.source = 'linkedin_list'
    WHERE j.role_family <> 'Other' AND j.has_skills
), cohort AS (
    SELECT role_family, COUNT(*) AS n_role FROM analytics.jobs_dedup
    WHERE role_family <> 'Other' AND has_skills GROUP BY role_family
), overall AS (
    SELECT skill_id, COUNT(DISTINCT job_id)::numeric
           / (SELECT COUNT(*) FROM analytics.jobs_dedup WHERE role_family <> 'Other' AND has_skills) AS share_all
    FROM base GROUP BY skill_id
), counts AS (
    SELECT b.role_family, b.skill_id, COUNT(DISTINCT b.job_id) AS n_jobs
    FROM base b GROUP BY b.role_family, b.skill_id
)
SELECT c.role_family,
       s.skill_id,
       s.canonical_name                                       AS skill,
       s.category,
       s.in_taxonomy,
       c.n_jobs,
       co.n_role                                              AS cohort_size,
       ROUND(100.0 * c.n_jobs / co.n_role, 2)                 AS pct_of_role,
       analytics.wilson_low(c.n_jobs, co.n_role)              AS ci95_low,
       analytics.wilson_high(c.n_jobs, co.n_role)             AS ci95_high,
       ROUND((c.n_jobs::numeric / co.n_role) / NULLIF(o.share_all, 0), 2) AS lift_vs_all_roles,
       RANK() OVER (PARTITION BY c.role_family ORDER BY c.n_jobs DESC)    AS rank_in_role
FROM counts c
JOIN cohort co  ON co.role_family = c.role_family
JOIN overall o  ON o.skill_id = c.skill_id
JOIN core.skills s ON s.skill_id = c.skill_id
WHERE co.n_role >= (SELECT min_cohort FROM params);
CREATE INDEX ON analytics.skill_demand (role_family, rank_in_role);

DROP TABLE IF EXISTS analytics.role_comparison;
CREATE TABLE analytics.role_comparison AS
SELECT skill,
       MAX(pct_of_role) FILTER (WHERE role_family = 'Data Analyst')       AS data_analyst,
       MAX(pct_of_role) FILTER (WHERE role_family = 'BI Analyst')         AS bi_analyst,
       MAX(pct_of_role) FILTER (WHERE role_family = 'Data Scientist')     AS data_scientist,
       MAX(pct_of_role) FILTER (WHERE role_family = 'ML Engineer')        AS ml_engineer,
       MAX(pct_of_role) FILTER (WHERE role_family = 'Data Engineer')      AS data_engineer,
       MAX(pct_of_role) FILTER (WHERE role_family = 'Analytics Engineer') AS analytics_engineer,
       MAX(pct_of_role) - MIN(pct_of_role)                                AS spread_pct_points
FROM analytics.skill_demand
WHERE in_taxonomy
GROUP BY skill;

DROP TABLE IF EXISTS analytics.skill_by_seniority;
CREATE TABLE analytics.skill_by_seniority AS
WITH cohort AS (
    SELECT role_family, seniority, COUNT(*) AS n
    FROM analytics.jobs_dedup WHERE role_family <> 'Other' AND has_skills
    GROUP BY role_family, seniority
)
SELECT j.role_family, j.seniority, s.canonical_name AS skill, co.n AS cohort_size,
       COUNT(DISTINCT j.job_id) AS n_jobs,
       ROUND(100.0 * COUNT(DISTINCT j.job_id) / co.n, 2) AS pct_of_cohort,
       analytics.wilson_low(COUNT(DISTINCT j.job_id), co.n)  AS ci95_low,
       analytics.wilson_high(COUNT(DISTINCT j.job_id), co.n) AS ci95_high
FROM analytics.jobs_dedup j
JOIN core.job_skills js ON js.job_id = j.job_id AND js.source = 'linkedin_list'
JOIN core.skills s ON s.skill_id = js.skill_id AND s.in_taxonomy
JOIN cohort co ON co.role_family = j.role_family AND co.seniority = j.seniority
WHERE co.n >= (SELECT min_cohort FROM params)
GROUP BY j.role_family, j.seniority, s.canonical_name, co.n;

DROP TABLE IF EXISTS analytics.skill_cooccurrence;
CREATE TABLE analytics.skill_cooccurrence AS
WITH scoped AS (
    SELECT js.job_id, js.skill_id
    FROM core.job_skills js JOIN analytics.jobs_dedup j ON j.job_id = js.job_id
    WHERE js.source = 'linkedin_list' AND j.role_family <> 'Other'
), top_skills AS (
    SELECT skill_id, COUNT(*) AS n FROM scoped GROUP BY skill_id ORDER BY n DESC LIMIT 300
), total AS (SELECT COUNT(DISTINCT job_id)::numeric AS n FROM scoped)
SELECT sa.canonical_name AS skill_a,
       sb.canonical_name AS skill_b,
       COUNT(*)                                                      AS n_together,
       ROUND(COUNT(*) / (SELECT n FROM total), 4)                    AS support,
       ROUND(COUNT(*)::numeric / ta.n, 4)                            AS confidence_a_to_b,
       ROUND((COUNT(*) / (SELECT n FROM total)) / ((ta.n / (SELECT n FROM total)) * (tb.n / (SELECT n FROM total))), 2) AS lift
FROM scoped a
JOIN scoped b       ON a.job_id = b.job_id AND a.skill_id < b.skill_id
JOIN top_skills ta  ON ta.skill_id = a.skill_id
JOIN top_skills tb  ON tb.skill_id = b.skill_id
JOIN core.skills sa ON sa.skill_id = a.skill_id
JOIN core.skills sb ON sb.skill_id = b.skill_id
GROUP BY sa.canonical_name, sb.canonical_name, ta.n, tb.n
HAVING COUNT(*) >= (SELECT min_pair FROM params);

DROP TABLE IF EXISTS analytics.skill_by_country;
CREATE TABLE analytics.skill_by_country AS
WITH cohort AS (
    SELECT country, role_family, COUNT(*) AS n
    FROM analytics.jobs_dedup WHERE role_family <> 'Other' AND has_skills AND country IS NOT NULL
    GROUP BY country, role_family
), ranked AS (
    SELECT j.country, j.role_family, s.canonical_name AS skill, co.n AS cohort_size,
           COUNT(*) AS n_jobs,
           ROUND(100.0 * COUNT(*) / co.n, 2) AS pct_of_cohort,
           analytics.wilson_low(COUNT(*), co.n)  AS ci95_low,
           analytics.wilson_high(COUNT(*), co.n) AS ci95_high,
           ROW_NUMBER() OVER (PARTITION BY j.country, j.role_family ORDER BY COUNT(*) DESC) AS rn
    FROM analytics.jobs_dedup j
    JOIN core.job_skills js ON js.job_id = j.job_id AND js.source = 'linkedin_list'
    JOIN core.skills s ON s.skill_id = js.skill_id
    JOIN cohort co ON co.country = j.country AND co.role_family = j.role_family
    WHERE co.n >= (SELECT min_cohort FROM params)
    GROUP BY j.country, j.role_family, s.canonical_name, co.n
)
SELECT * FROM ranked WHERE rn <= 15;

DROP TABLE IF EXISTS analytics.postings_by_day;
CREATE TABLE analytics.postings_by_day AS
SELECT first_seen, role_family, COUNT(*) AS n_jobs
FROM core.jobs WHERE role_family <> 'Other' AND first_seen IS NOT NULL
GROUP BY first_seen, role_family;
