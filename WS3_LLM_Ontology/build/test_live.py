"""Live test with the real Gemini API: does the LLM write correct SPARQL?

Put your key in .env as GEMINI_API_KEY=... (or set the environment variable).
Run:  .venv/bin/python build/test_live.py
Uses about 25 requests.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build"))
envfile = ROOT / ".env"
if envfile.exists():
    for line in envfile.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep and not k.strip().startswith("#") and v.strip():
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("Put your key in .env as GEMINI_API_KEY=... and run again.")

import siker_helpers as sh  # noqa: E402
from examples import EXAMPLES  # noqa: E402

sh.setup_llm()
print("\n--- plain LLM ---")
print(sh.ask_llm("In one sentence: what is Tulsi used for in Ayurveda?"))

g = sh.load_ontology(str(ROOT / "data" / "ayurveda_sample.owl"))
sh.setup_graph_rag(g, examples=EXAMPLES)

# question -> a word that must appear in the facts
TESTS = [
    ("Which plants contain quercetin?", {"Neem", "Amalaki", "Mandukaparni"}),
    ("Which plants are used for memory loss, and which part of each plant is used?",
     {"Brahmi", "Mandukaparni", "Vacha", "Shankhapushpi"}),
    ("How many phytochemicals does Ashwagandha have?", {"4"}),
    ("Which plants share compounds with Brahmi?", {"Tulsi"}),
    ("Which chemical class does curcumin belong to?", {"Phenolic compound"}),
    ("what r the chemicals in tulsi", {"Eugenol"}),                  # informal spelling
    ("Which plants of the Zingiberaceae family are there?", {"Haridra", "Shunthi"}),
    ("Which alkaloids are found in Guduchi?", {"Berberine"}),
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
        print(res["facts"].head())
    print("  ->", res["answer"][:200].replace("\n", " "))
print(f"\nGraph RAG: {passed}/{len(TESTS)} passed")

print("\n--- PDF RAG ---")
text = sh.load_pdf(str(ROOT / "data" / "ayurveda_plants.pdf"))
db = sh.build_vector_db(sh.make_chunks(text))
print(sh.ask_pdf(db, "Which plant is good for the voice?", show_steps=False))
print(sh.ask_pdf(db, "Which plants contain quercetin? List all of them.", show_steps=False))
