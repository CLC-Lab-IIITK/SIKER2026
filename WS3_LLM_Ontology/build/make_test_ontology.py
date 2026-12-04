"""
Builds a SECOND test ontology the way a Protégé beginner would save it, to check that
the notebook works with participants' own Day 1 files (not only our sample).

Differences from data/ayurveda_sample.owl, on purpose:
  - Protégé default IRIs (http://www.semanticweb.org/...) with the empty ':' prefix
  - NO rdfs:label anywhere (names only in the IRIs, with underscores and diacritics)
  - NO rdfs:domain / rdfs:range on the properties
  - a different domain: Medhya Rasayana (functions, conditions, plants, actions)

Source: ../Relationship Table Medhya rasayana - Sheet1 (1).csv
Output: build/test_data/medhya_rasayana.owl

Run:  .venv/bin/python build/make_test_ontology.py
"""
import csv
from pathlib import Path

from rdflib import OWL, RDF, Graph, Literal, Namespace, URIRef

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT.parent / "Relationship Table Medhya rasayana - Sheet1 (1).csv"
OUT = ROOT / "build" / "test_data" / "medhya_rasayana.owl"
NS = Namespace("http://www.semanticweb.org/user/ontologies/2026/11/medhya-rasayana#")


def iri(name):
    return NS[name.strip().replace(" ", "_").replace("/", "_")]


g = Graph()
g.bind("", NS)
g.add((URIRef(str(NS).rstrip("#")), RDF.type, OWL.Ontology))
for c in ("PhysiologicalFunction", "PathologicalCondition", "Plant", "Action", "ClassicalReference"):
    g.add((NS[c], RDF.type, OWL.Class))
for p in ("treats", "disturbs", "hasAction", "describedIn"):
    g.add((NS[p], RDF.type, OWL.ObjectProperty))

with open(CSV, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        func, cond, plant = row["Physiological / Functional"], row["Pathological"], row["Pharmacotherapeutics"]
        action, ref = row["Action"].strip(), row["References"].strip()
        for name, cls in ((func, "PhysiologicalFunction"), (cond, "PathologicalCondition"), (plant, "Plant")):
            g.add((iri(name), RDF.type, OWL.NamedIndividual))
            g.add((iri(name), RDF.type, NS[cls]))
        g.add((iri(plant), NS.treats, iri(cond)))
        g.add((iri(cond), NS.disturbs, iri(func)))
        if action:
            g.add((iri(action), RDF.type, NS.Action))
            g.add((iri(plant), NS.hasAction, iri(action)))
        if ref:
            g.add((iri(ref), RDF.type, NS.ClassicalReference))
            g.add((iri(plant), NS.describedIn, iri(ref)))

OUT.parent.mkdir(exist_ok=True)
g.serialize(OUT, format="xml")
print(f"wrote {OUT} ({len(g)} triples)")
