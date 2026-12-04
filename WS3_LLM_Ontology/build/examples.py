"""Few-shot examples (question -> SPARQL) for the sample ontology.
The same text is pasted into the notebook so participants can read and edit it."""

EXAMPLES = [
    ("Which phytochemicals are found in Tulsi?", """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX ay: <http://www.siker2026.org/ontology/ayurveda#>
SELECT DISTINCT ?phytochemical WHERE {
  ?plant rdfs:label ?plantName .
  FILTER(LCASE(STR(?plantName)) = "tulsi")
  ?plant ay:hasPhytochemical ?p .
  ?p rdfs:label ?phytochemical .
}"""),
    ("Which plants are used for fever?", """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX ay: <http://www.siker2026.org/ontology/ayurveda#>
SELECT DISTINCT ?plantName WHERE {
  ?use rdfs:label ?useName .
  FILTER(LCASE(STR(?useName)) = "fever")
  ?plant ay:hasTherapeuticUse ?use .
  ?plant rdfs:label ?plantName .
}"""),
    ("How many phytochemicals does Neem have?", """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX ay: <http://www.siker2026.org/ontology/ayurveda#>
SELECT (COUNT(DISTINCT ?p) AS ?count) WHERE {
  ?plant rdfs:label ?plantName .
  FILTER(LCASE(STR(?plantName)) = "neem")
  ?plant ay:hasPhytochemical ?p .
}"""),
    ("Which plants share a phytochemical with Amalaki?", """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX ay: <http://www.siker2026.org/ontology/ayurveda#>
SELECT DISTINCT ?otherPlant ?sharedPhytochemical WHERE {
  ?plant rdfs:label ?plantName .
  FILTER(LCASE(STR(?plantName)) = "amalaki")
  ?plant ay:hasPhytochemical ?p .
  ?other ay:hasPhytochemical ?p .
  FILTER(?other != ?plant)
  ?other rdfs:label ?otherPlant .
  ?p rdfs:label ?sharedPhytochemical .
}"""),
]
