"""Offline tests for siker_helpers (no API key needed).
The LLM is replaced by a fake that returns the hand-written example queries.

Run:  .venv/bin/python build/test_offline.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build"))

import siker_helpers as sh  # noqa: E402
from examples import EXAMPLES  # noqa: E402

g = sh.load_ontology(str(ROOT / "data" / "ayurveda_sample.owl"))
sh.check_ontology(g)
sh.show_items(g, "Plant")
print()
print(sh.get_schema(g)[:1500], "...\n")

expected = {
    0: {"Eugenol", "Ursolic acid", "Rosmarinic acid", "Carvacrol", "Linalool",
        "Apigenin", "Luteolin", "Orientin"},
    1: {"Tulsi", "Neem", "Guduchi"},
    2: {"6"},
    3: None,
}
for i, (q, sparql) in enumerate(EXAMPLES):
    df = sh.run_sparql(g, sparql)
    got = set(df.iloc[:, 0])
    print(f"Q{i}: {q} -> {len(df)} rows")
    if expected[i] is not None:
        assert got == expected[i], (q, got)
    else:
        print(df.to_string(index=False))

# prefixes are added automatically when the LLM forgets them
df = sh.run_sparql(g, 'SELECT ?n WHERE { ?p a ay:Plant ; rdfs:label ?n }')
assert len(df) == 15, len(df)

# ASK query
df = sh.run_sparql(g, 'ASK { ?p rdfs:label "Tulsi" }')
assert df.iloc[0, 0] == "yes"

# --- Graph RAG with a fake LLM -------------------------------------------
calls = []


def fake_llm(prompt, system=None, temperature=0.3):
    calls.append(system[:30] if system else "")
    if system == sh.SPARQL_SYSTEM:
        if "previous query" in prompt:          # second attempt -> correct query
            return "```sparql\n" + EXAMPLES[1][1] + "\n```"
        return "SELECT ?x WHERE { ?x ay:noSuchProperty ?y }"   # first attempt: empty
    return "Tulsi, Neem and Guduchi are used for fever."


sh.ask_llm = fake_llm
sh.setup_graph_rag(g, examples=EXAMPLES)
res = sh._graph_rag.answer("Which plants help with fever?")
assert len(res["attempts"]) == 2 and len(res["facts"]) == 3, res["attempts"]
print("\nRetry works:", res["attempts"][0][1], "->", len(res["facts"]), "rows")

# --- PDF RAG pieces -------------------------------------------------------
text = sh.load_pdf(str(ROOT / "data" / "ayurveda_plants.pdf"))
chunks = sh.make_chunks(text)
assert all(len(c) < 800 for c in chunks)
db = sh.build_vector_db(chunks)
docs = sh.search_pdf(db, "Which plant improves the voice of singers?", show_results=False)
assert "Yashtimadhu" in docs[0] or "singer" in docs[0].lower(), docs[0][:200]
print("Top PDF match:", docs[0][:120], "...")
sh.similarity("Tulsi is used for cough", "Holy basil helps with cold")
sh.similarity("Tulsi is used for cough", "The train leaves at 5 pm")

# --- OWL/XML file gives a friendly message ---------------------------------
bad = ROOT / "build" / "_owlxml_test.owl"
bad.write_text('<?xml version="1.0"?>\n<Ontology xmlns="http://www.w3.org/2002/07/owl#"></Ontology>')
try:
    sh.load_ontology(str(bad))
    raise AssertionError("should fail")
except sh.FriendlyError as e:
    print("Friendly error OK:", str(e).splitlines()[0])
finally:
    bad.unlink()

# --- WebProtégé-style .zip is unzipped and loaded ---------------------------
import shutil, tempfile, zipfile  # noqa: E401,E402
tmp = Path(tempfile.mkdtemp())
try:
    zpath = tmp / "Test-ontologies-owl-REVISION-HEAD.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.write(ROOT / "data" / "ayurveda_sample.owl", "Test-ontologies-owl-REVISION-HEAD/root-ontology.owl")
    gz = sh.load_ontology(str(zpath))
    assert len(gz) == len(g), "zip should load the same ontology"
    print("Zip loading OK")
finally:
    shutil.rmtree(tmp)

# --- Day 1 ontology (from the Day 1 repo folder) loads and gets labels -----
d1 = sh.load_ontology(str(ROOT / "data" / "day1_plant_information.rdf"))
names = {sh.label(d1, s) for s in sh._instances(d1, sh._find_class(d1, "Plant"))}
assert names == {"Abelmoschus esculentus", "Abrus precatorius"}, names
print("Day 1 ontology OK:", sorted(names))

print("\nALL OFFLINE TESTS PASSED")
