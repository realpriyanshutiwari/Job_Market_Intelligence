"""Show exactly what the skill NER model tagged in a resume: mention -> skill (score).

    python scripts/debug_skills.py path/to/resume.pdf
"""
import sys
from pathlib import Path

from jmi.app.resume import extract_resume_text
from jmi.skills.extract import AUTO_ACCEPT_SCORE, extract_skills

path = Path(sys.argv[1])
text, warn = extract_resume_text(path.read_bytes(), path.name)
if warn:
    print("warning:", warn)
for h in sorted(extract_skills(text), key=lambda h: h.start):
    line_start = text.rfind("\n", 0, h.start) + 1
    context = text[line_start:h.start].strip()[-35:]
    flag = "TICKED " if h.in_taxonomy and h.score >= AUTO_ACCEPT_SCORE else "unsure " if h.in_taxonomy else "other  "
    print(f"{flag} {h.score:.2f}  {h.mention!r:<30} -> {h.skill if h.in_taxonomy else '-':<22} | ...{context}")
