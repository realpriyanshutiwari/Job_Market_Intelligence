"""Which neural models are loaded on this machine (and what to do about missing ones)."""
from jmi.nlp.encoder import status

for k, v in status().items():
    print(f"{'OK     ' if not v.startswith('MISSING') else 'MISSING'}  {k:<26} {v}")
