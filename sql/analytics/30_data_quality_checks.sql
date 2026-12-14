SELECT 'duplicate source_job_link in core.jobs' AS check_name,
       (SELECT COUNT(*) - COUNT(DISTINCT source_job_link) FROM core.jobs) AS failing_rows
UNION ALL
SELECT 'orphan raw skills rows that reached core',
       (SELECT COUNT(*) FROM core.job_skills js
        JOIN core.jobs j ON j.job_id = js.job_id
        WHERE NOT EXISTS (SELECT 1 FROM raw.linkedin_job_postings_raw r WHERE r.job_link = j.source_job_link))
UNION ALL
SELECT 'job_descriptions with empty cleaned_text',
       (SELECT COUNT(*) FROM core.job_descriptions WHERE trim(cleaned_text) = '')
UNION ALL
SELECT 'has_skills flag disagrees with job_skills',
       (SELECT COUNT(*) FROM core.jobs j
        WHERE j.has_skills <> EXISTS (SELECT 1 FROM core.job_skills s WHERE s.job_id = j.job_id AND s.source = 'linkedin_list'))
UNION ALL
SELECT 'taxonomy aliases pointing at non-taxonomy skills',
       (SELECT COUNT(*) FROM core.skill_aliases a JOIN core.skills s ON s.skill_id = a.skill_id
        WHERE NOT s.in_taxonomy AND a.alias <> s.canonical_name)
UNION ALL
SELECT 'in-scope jobs with unknown seniority',
       (SELECT COUNT(*) FROM core.jobs WHERE role_family <> 'Other'
        AND seniority NOT IN ('Intern','Junior','Mid','Senior','Lead'))
UNION ALL
SELECT 'skill share outside its own 95% interval',
       (SELECT COUNT(*) FROM analytics.skill_demand WHERE pct_of_role < ci95_low OR pct_of_role > ci95_high)
UNION ALL
SELECT 'extraction-error text stored as a skill',
       (SELECT COUNT(*) FROM core.skills WHERE canonical_name ~* core.skills_junk_pattern())
UNION ALL
SELECT 'cleaned_text still has the scraped Show more/Show less trailer',
       (SELECT COUNT(*) FROM core.job_descriptions WHERE cleaned_text ~ 'Show more\s*Show less\s*$')
UNION ALL
SELECT 'cleaned_text still contains an e-mail address',
       (SELECT COUNT(*) FROM core.job_descriptions WHERE cleaned_text ~ '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]')
UNION ALL
SELECT 'job_descriptions without text_hash',
       (SELECT COUNT(*) FROM core.job_descriptions WHERE text_hash IS NULL)
UNION ALL
SELECT 'first_seen present in raw but not parsed',
       (SELECT COUNT(*) FROM core.jobs j JOIN raw.linkedin_job_postings_raw r ON r.job_link = j.source_job_link
        WHERE j.first_seen IS NULL AND nullif(trim(r.first_seen), '') IS NOT NULL);
