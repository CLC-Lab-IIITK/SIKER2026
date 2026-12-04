"""
Builds the sample IMPPAT-style ontology used in the SIKER 2026 WS3 notebook.

Output: data/ayurveda_sample.owl  (RDF/XML, opens in Protégé)

Structure
  Classes:   Plant, Phytochemical, ChemicalClass, PlantPart, TherapeuticUse
  Object properties:
      hasPhytochemical   Plant         -> Phytochemical
      hasTherapeuticUse  Plant         -> TherapeuticUse
      hasUsedPart        Plant         -> PlantPart
      belongsToClass     Phytochemical -> ChemicalClass
  Data properties:
      scientificName, englishName, family   (on Plant)

NOTE: The data is a small teaching sample curated from commonly reported
phytochemicals and traditional uses. Verify against IMPPAT
(https://cb.imsc.res.in/imppat/) before using it for anything beyond teaching.

Run:  python build/make_ontology.py
"""
from pathlib import Path

from rdflib import OWL, RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef

BASE = "http://www.siker2026.org/ontology/ayurveda#"
AY = Namespace(BASE)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
PLANTS = {
    # label: (scientific name, english name, family, parts, uses, phytochemicals)
    "Tulsi": ("Ocimum tenuiflorum", "Holy basil", "Lamiaceae",
              ["Leaf"],
              ["Cough", "Fever", "Respiratory disorders", "Stress"],
              ["Eugenol", "Ursolic acid", "Rosmarinic acid", "Carvacrol",
               "Linalool", "Apigenin", "Luteolin", "Orientin"]),
    "Neem": ("Azadirachta indica", "Neem", "Meliaceae",
             ["Leaf", "Bark"],
             ["Skin disorders", "Fever", "Worm infestation"],
             ["Azadirachtin", "Nimbin", "Nimbidin", "Gedunin", "Salannin", "Quercetin"]),
    "Ashwagandha": ("Withania somnifera", "Indian ginseng", "Solanaceae",
                    ["Root"],
                    ["Stress", "Fatigue", "Insomnia"],
                    ["Withaferin A", "Withanolide A", "Withanone", "Withanoside IV"]),
    "Haridra": ("Curcuma longa", "Turmeric", "Zingiberaceae",
                ["Rhizome"],
                ["Inflammation", "Wounds", "Skin disorders"],
                ["Curcumin", "Demethoxycurcumin", "Bisdemethoxycurcumin",
                 "ar-Turmerone", "Zingiberene"]),
    "Amalaki": ("Phyllanthus emblica", "Indian gooseberry", "Phyllanthaceae",
                ["Fruit"],
                ["Hyperacidity", "Indigestion", "Rejuvenation"],
                ["Gallic acid", "Ellagic acid", "Quercetin", "Kaempferol",
                 "Emblicanin A", "Corilagin"]),
    "Brahmi": ("Bacopa monnieri", "Water hyssop", "Plantaginaceae",
               ["Whole plant"],
               ["Memory loss", "Anxiety", "Epilepsy"],
               ["Bacoside A", "Bacopaside I", "Betulinic acid", "Luteolin", "Apigenin"]),
    "Guduchi": ("Tinospora cordifolia", "Heart-leaved moonseed", "Menispermaceae",
                ["Stem"],
                ["Fever", "Low immunity", "Rejuvenation"],
                ["Berberine", "Palmatine", "Magnoflorine", "Tinosporaside",
                 "Cordifolioside A"]),
    "Yashtimadhu": ("Glycyrrhiza glabra", "Licorice", "Fabaceae",
                    ["Root"],
                    ["Cough", "Hoarseness of voice", "Hyperacidity", "Fatigue"],
                    ["Glycyrrhizin", "Glabridin", "Liquiritin", "Isoliquiritigenin"]),
    "Mandukaparni": ("Centella asiatica", "Indian pennywort", "Apiaceae",
                     ["Whole plant"],
                     ["Memory loss", "Wounds", "Anxiety"],
                     ["Asiaticoside", "Madecassoside", "Asiatic acid",
                      "Quercetin", "Kaempferol"]),
    "Shunthi": ("Zingiber officinale", "Ginger", "Zingiberaceae",
                ["Rhizome"],
                ["Indigestion", "Nausea", "Cough"],
                ["6-Gingerol", "6-Shogaol", "Zingerone", "Zingiberene"]),
    "Haritaki": ("Terminalia chebula", "Chebulic myrobalan", "Combretaceae",
                 ["Fruit"],
                 ["Constipation", "Indigestion", "Rejuvenation"],
                 ["Chebulagic acid", "Chebulinic acid", "Gallic acid",
                  "Ellagic acid", "Corilagin"]),
    "Pippali": ("Piper longum", "Long pepper", "Piperaceae",
                ["Fruit"],
                ["Cough", "Asthma", "Indigestion"],
                ["Piperine", "Piperlongumine"]),
    "Jatamansi": ("Nardostachys jatamansi", "Spikenard", "Caprifoliaceae",
                  ["Rhizome"],
                  ["Insomnia", "Anxiety"],
                  ["Jatamansone", "Nardostachone"]),
    "Vacha": ("Acorus calamus", "Sweet flag", "Acoraceae",
              ["Rhizome"],
              ["Speech disorders", "Memory loss", "Epilepsy"],
              ["beta-Asarone", "alpha-Asarone"]),
    "Shankhapushpi": ("Convolvulus pluricaulis", "Shankhapushpi", "Convolvulaceae",
                      ["Whole plant"],
                      ["Memory loss", "Anxiety", "Insomnia"],
                      ["Scopoletin", "Kaempferol", "Convolamine"]),
}

CHEMICAL_CLASS = {
    "Flavonoid": ["Apigenin", "Luteolin", "Orientin", "Quercetin", "Kaempferol",
                  "Glabridin", "Liquiritin", "Isoliquiritigenin"],
    "Terpenoid": ["Ursolic acid", "Carvacrol", "Linalool", "Azadirachtin", "Nimbin",
                  "Nimbidin", "Gedunin", "Salannin", "ar-Turmerone", "Zingiberene",
                  "Bacoside A", "Bacopaside I", "Betulinic acid", "Asiaticoside",
                  "Madecassoside", "Asiatic acid", "Glycyrrhizin", "Jatamansone",
                  "Nardostachone", "Tinosporaside", "Cordifolioside A"],
    "Steroidal lactone": ["Withaferin A", "Withanolide A", "Withanone", "Withanoside IV"],
    "Alkaloid": ["Berberine", "Palmatine", "Magnoflorine", "Piperine",
                 "Piperlongumine", "Convolamine"],
    "Phenolic compound": ["Eugenol", "Rosmarinic acid", "Curcumin", "Demethoxycurcumin",
                          "Bisdemethoxycurcumin", "Gallic acid", "Ellagic acid",
                          "6-Gingerol", "6-Shogaol", "Zingerone", "beta-Asarone",
                          "alpha-Asarone", "Scopoletin"],
    "Tannin": ["Emblicanin A", "Corilagin", "Chebulagic acid", "Chebulinic acid"],
}


def iri_name(label: str) -> str:
    """'Withaferin A' -> 'Withaferin_A', '6-Gingerol' -> 'C_6-Gingerol'."""
    name = label.replace(" ", "_")
    return name if name[0].isalpha() else "C_" + name


def build() -> Graph:
    g = Graph()
    g.bind("ay", AY)
    g.bind("owl", OWL)

    onto = URIRef(BASE.rstrip("#"))
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.label, Literal("SIKER 2026 Ayurveda sample ontology")))
    g.add((onto, RDFS.comment, Literal(
        "Teaching sample: medicinal plants, phytochemicals, plant parts and "
        "therapeutic uses, modelled after IMPPAT. Verify data against IMPPAT.")))

    def cls(name, label, comment):
        g.add((AY[name], RDF.type, OWL.Class))
        g.add((AY[name], RDFS.label, Literal(label)))
        g.add((AY[name], RDFS.comment, Literal(comment)))

    cls("Plant", "Plant", "A medicinal plant used in Ayurveda.")
    cls("Phytochemical", "Phytochemical", "A chemical compound found in a plant.")
    cls("ChemicalClass", "Chemical class", "A group of phytochemicals, e.g. flavonoid.")
    cls("PlantPart", "Plant part", "A part of the plant used as medicine, e.g. root.")
    cls("TherapeuticUse", "Therapeutic use", "A condition the plant is traditionally used for.")

    def objprop(name, label, domain, rng):
        g.add((AY[name], RDF.type, OWL.ObjectProperty))
        g.add((AY[name], RDFS.label, Literal(label)))
        g.add((AY[name], RDFS.domain, AY[domain]))
        g.add((AY[name], RDFS.range, AY[rng]))

    objprop("hasPhytochemical", "has phytochemical", "Plant", "Phytochemical")
    objprop("hasTherapeuticUse", "has therapeutic use", "Plant", "TherapeuticUse")
    objprop("hasUsedPart", "has used part", "Plant", "PlantPart")
    objprop("belongsToClass", "belongs to class", "Phytochemical", "ChemicalClass")

    def dataprop(name, label):
        g.add((AY[name], RDF.type, OWL.DatatypeProperty))
        g.add((AY[name], RDFS.label, Literal(label)))
        g.add((AY[name], RDFS.domain, AY.Plant))
        g.add((AY[name], RDFS.range, XSD.string))

    dataprop("scientificName", "scientific name")
    dataprop("englishName", "english name")
    dataprop("family", "family")

    def individual(label, cls_name):
        node = AY[iri_name(label)]
        g.add((node, RDF.type, OWL.NamedIndividual))
        g.add((node, RDF.type, AY[cls_name]))
        g.add((node, RDFS.label, Literal(label)))
        return node

    for cc, chems in CHEMICAL_CLASS.items():
        cc_node = individual(cc, "ChemicalClass")
        for chem in chems:
            g.add((individual(chem, "Phytochemical"), AY.belongsToClass, cc_node))

    for plant, (sci, eng, fam, parts, uses, chems) in PLANTS.items():
        p = individual(plant, "Plant")
        g.add((p, AY.scientificName, Literal(sci)))
        g.add((p, AY.englishName, Literal(eng)))
        g.add((p, AY.family, Literal(fam)))
        for part in parts:
            g.add((p, AY.hasUsedPart, individual(part, "PlantPart")))
        for use in uses:
            g.add((p, AY.hasTherapeuticUse, individual(use, "TherapeuticUse")))
        for chem in chems:
            g.add((p, AY.hasPhytochemical, individual(chem, "Phytochemical")))

    # sanity: every phytochemical used by a plant has a chemical class
    all_classified = {c for cs in CHEMICAL_CLASS.values() for c in cs}
    used = {c for v in PLANTS.values() for c in v[5]}
    missing = used - all_classified
    assert not missing, f"phytochemicals without a chemical class: {missing}"
    return g


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "ayurveda_sample.owl"
    out.parent.mkdir(exist_ok=True)
    graph = build()
    graph.serialize(out, format="xml")
    print(f"wrote {out}  ({len(graph)} triples)")
