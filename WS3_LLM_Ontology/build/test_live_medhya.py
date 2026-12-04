"""Live test on the Protégé-style Medhya Rasayana ontology, with NO few-shot examples
(the situation of a participant using the template notebook).

Run:  .venv/bin/python build/make_test_ontology.py && .venv/bin/python build/test_live_medhya.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for line in (ROOT / ".env").read_text().splitlines():
    k, sep, v = line.partition("=")
    if sep and not k.startswith("#") and v.strip():
        os.environ.setdefault(k.strip(), v.strip())

import siker_helpers as sh  # noqa: E402

sh.setup_llm()
g = sh.load_ontology(str(ROOT / "build" / "test_data" / "medhya_rasayana.owl"))
sh.check_ontology(g)
print()
print(sh.get_schema(g)[:1200], "...")
sh.setup_graph_rag(g, examples=[], topic="Medhya Rasayana in Ayurveda")

TESTS = [
    ("Which plants treat Smritinasa?", {"Brahmi", "Shankhapushpi", "Mandukaparni"}),
    ("How many conditions does Ashwagandha treat?", {"3"}),
    ("Which physiological functions are disturbed by Unmada?", {"Medhya", "Manas", "Sattva", "Ojas"}),
    ("Which plants treat conditions that disturb Smriti?", {"Brahmi", "Mandukaparni", "Shankhapushpi"}),
    ("In which classical text is Jatamansi described?",
     {"Charaka samhita Sutrasthana Shadvirechaneeya 4th chapter"}),
    ("what does brahmi cure", {"Unmada", "Apasmara"}),
]
passed = 0
for q, must in TESTS:
    res = sh._graph_rag.answer(q)
    found = set(res["facts"].astype(str).values.ravel()) if len(res["facts"]) else set()
    ok = must <= found
    passed += ok
    print(f"\n{'PASS' if ok else 'FAIL'} [{len(res['attempts'])} tries] {q}")
    if not ok:
        print(res["sparql"])
        print(res["facts"].head(10))
    print("  ->", res["answer"][:250].replace("\n", " "))
print(f"\nProtégé-style ontology, no examples: {passed}/{len(TESTS)} passed")
