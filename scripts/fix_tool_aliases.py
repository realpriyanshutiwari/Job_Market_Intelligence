"""One-off: Jira/Confluence were aliases of 'Project Management' (a tool is not the skill). The alias is removed from
config/skills_taxonomy.csv; this deletes the NER links already stored with that mapping, so you don't have to
re-run the 2-hour extraction. Run it, then: python -m jmi.cleaning.transform ; python -m jmi.analytics"""
from jmi.db import connect_raw

with connect_raw() as conn:
    n = conn.execute("""
        DELETE FROM core.job_skills js USING core.skills s
        WHERE js.skill_id = s.skill_id AND s.canonical_name = 'Project Management' AND js.source = 'ner_model'
          AND lower(js.raw_mention) ~ '^(jira|confluence)'""").rowcount
    a = conn.execute("""
        DELETE FROM core.skill_aliases al USING core.skills s
        WHERE al.skill_id = s.skill_id AND s.canonical_name = 'Project Management'
          AND al.alias IN ('jira', 'confluence')""").rowcount
    conn.commit()
print(f"removed {n} Jira/Confluence -> Project Management NER links and {a} stale aliases")
