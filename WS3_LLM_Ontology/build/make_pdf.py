"""
Builds the sample PDF used in the vector-RAG part of the SIKER 2026 WS3 notebook.

Output: data/ayurveda_plants.pdf

The PDF holds descriptive monographs (properties, actions, formulations) for the
same 15 plants as the sample ontology. It names only one or two key compounds per
plant on purpose, so that:
  - descriptive questions ("How is Brahmi described in Ayurveda?") work best with PDF RAG
  - list / count / link questions ("Which plants contain quercetin?") work best with Graph RAG

NOTE: Teaching sample only. Verify against the Ayurvedic Pharmacopoeia of India.

Run:  python build/make_pdf.py
"""
from pathlib import Path

from fpdf import FPDF

INTRO = (
    "This booklet gives short descriptions of fifteen medicinal plants commonly used "
    "in Ayurveda. For each plant it lists the Sanskrit name, botanical name, the part "
    "used, its Ayurvedic properties (Rasa - taste, Guna - qualities, Virya - potency, "
    "Vipaka - post-digestive effect), its main actions (Karma), traditional uses and "
    "some classical formulations in which it appears. It is a teaching sample prepared "
    "for the SIKER 2026 workshop and is not a clinical reference."
)

# (name, botanical, part, rasa, guna, virya, vipaka, karma, description, formulations)
MONOGRAPHS = [
    ("Tulsi", "Ocimum tenuiflorum (Lamiaceae)", "Leaf",
     "Katu, Tikta", "Laghu, Ruksha", "Ushna", "Katu",
     "Kaphahara, Vatahara, Shwasahara (relieves breathing difficulty), Jwaraghna (reduces fever)",
     "Tulsi is a sacred plant grown in most Indian homes. The fresh leaves are taken as juice "
     "(swarasa) or made into a decoction with ginger and black pepper for cough, cold and fever. "
     "It is also used to calm the mind during stress. Its pleasant aroma comes mainly from eugenol.",
     "Tulsi swarasa, Tribhuvanakirti rasa (as an ingredient for bhavana)"),
    ("Neem (Nimba)", "Azadirachta indica (Meliaceae)", "Leaf, Bark",
     "Tikta, Kashaya", "Laghu", "Sheeta", "Katu",
     "Kushthaghna (beneficial in skin diseases), Krimighna (anthelmintic), Jwaraghna",
     "Neem is known as the village pharmacy. A paste of the leaves is applied on skin "
     "eruptions and wounds, and a decoction of the bark is given in fever. Neem twigs are "
     "used for cleaning teeth. Its bitter principle azadirachtin is also used as a natural "
     "insecticide in agriculture.",
     "Nimbadi churna, Panchatikta ghrita"),
    ("Ashwagandha", "Withania somnifera (Solanaceae)", "Root",
     "Tikta, Kashaya, Madhura", "Laghu, Snigdha", "Ushna", "Madhura",
     "Balya (strength promoting), Rasayana (rejuvenative), Vajikara, Nidrajanana (promotes sleep)",
     "The name means 'smell of a horse', referring to both the odour of the root and the "
     "strength it is believed to give. The root powder is traditionally taken with warm milk "
     "and ghee at night for weakness, stress and poor sleep. Withaferin A is one of its "
     "best-studied compounds.",
     "Ashwagandharishta, Ashwagandhadi lehya, Ashwagandha churna"),
    ("Haridra (Turmeric)", "Curcuma longa (Zingiberaceae)", "Rhizome",
     "Tikta, Katu", "Ruksha, Laghu", "Ushna", "Katu",
     "Varnya (improves complexion), Vranaropana (heals wounds), Kushthaghna, Pramehaghna",
     "Turmeric is used daily in Indian cooking. The dried rhizome powder is applied on wounds "
     "and mixed with milk for cough and body pain. It is also part of bathing and beauty "
     "rituals. The yellow colour is due to curcumin.",
     "Haridra khanda, Nisha amalaki churna"),
    ("Amalaki (Amla)", "Phyllanthus emblica (Phyllanthaceae)", "Fruit",
     "All tastes except Lavana; Amla (sour) is predominant", "Guru, Ruksha", "Sheeta", "Madhura",
     "Rasayana, Chakshushya (good for eyes), Vayasthapana (anti-ageing), Amlapittahara",
     "Amalaki is considered one of the best rejuvenating fruits. It is eaten fresh, dried or "
     "as a preserve (murabba). Because of its cooling nature it is used in hyperacidity and "
     "burning sensation. It is very rich in vitamin C.",
     "Chyawanprash, Triphala churna, Dhatri lauha"),
    ("Brahmi", "Bacopa monnieri (Plantaginaceae)", "Whole plant",
     "Tikta, Kashaya", "Laghu", "Sheeta", "Madhura",
     "Medhya (improves intellect and memory), Manasa doshahara, Apasmarahara",
     "Brahmi is a small creeping herb of marshy places. It is one of the four Medhya Rasayanas "
     "described by Charaka for improving memory and intellect, and is given to students and "
     "the elderly. It is also used in anxiety and epilepsy. Bacosides are its main active "
     "compounds.",
     "Brahmi ghrita, Saraswatarishta, Brahmi vati"),
    ("Guduchi (Giloy)", "Tinospora cordifolia (Menispermaceae)", "Stem",
     "Tikta, Kashaya", "Guru, Snigdha", "Ushna", "Madhura",
     "Rasayana, Jwaraghna, Tridoshashamaka (balances all three doshas)",
     "Guduchi is a climbing shrub, also called Amrita, the nectar of immortality. A decoction "
     "of the stem is widely used in chronic and recurring fevers and to improve immunity. "
     "The starch extracted from the stem is called Guduchi satva.",
     "Guduchi satva, Amritarishta, Guduchyadi kashaya"),
    ("Yashtimadhu (Licorice)", "Glycyrrhiza glabra (Fabaceae)", "Root",
     "Madhura", "Guru, Snigdha", "Sheeta", "Madhura",
     "Kanthya (good for the throat and voice), Varnya, Jivaniya, Vranaropana",
     "Yashtimadhu means 'sweet stick'. Singers chew the root to improve the voice, and it is "
     "used for dry cough, sore throat and hyperacidity. Its sweetness comes from glycyrrhizin.",
     "Yashtimadhu churna, Yashtimadhu ghrita"),
    ("Mandukaparni", "Centella asiatica (Apiaceae)", "Whole plant",
     "Tikta", "Laghu", "Sheeta", "Madhura",
     "Medhya, Vranaropana, Kushthaghna",
     "Mandukaparni grows in moist places and its round leaves resemble a frog's foot, which "
     "gives the plant its name. Charaka includes its fresh juice among the Medhya Rasayanas. "
     "It is also applied on wounds and skin diseases. Asiaticoside is a key compound.",
     "Mandukaparni swarasa"),
    ("Shunthi (Dry ginger)", "Zingiber officinale (Zingiberaceae)", "Rhizome",
     "Katu", "Laghu, Snigdha", "Ushna", "Madhura",
     "Deepana (improves appetite), Pachana (digestive), Shothahara, Vatakaphahara",
     "Dry ginger is called Vishwabheshaja, the universal medicine. It is added to most "
     "digestive formulations and is taken with warm water for indigestion and nausea. "
     "Fresh ginger (Ardraka) and dry ginger have slightly different properties. Gingerols "
     "give ginger its pungency.",
     "Trikatu churna, Sounthi khanda"),
    ("Haritaki", "Terminalia chebula (Combretaceae)", "Fruit",
     "All tastes except Lavana; Kashaya is predominant", "Laghu, Ruksha", "Ushna", "Madhura",
     "Rasayana, Anulomana (helps downward movement of vata), Deepana, Pachana",
     "Haritaki is called the 'king of medicines' in Tibetan medicine. It is a mild laxative "
     "and is used for constipation and indigestion. With Amalaki and Bibhitaki it forms the "
     "famous Triphala. Chebulagic acid is one of its tannins.",
     "Triphala churna, Abhayarishta, Agastya haritaki rasayana"),
    ("Pippali (Long pepper)", "Piper longum (Piperaceae)", "Fruit",
     "Katu", "Laghu, Snigdha, Tikshna", "Anushna (mildly hot)", "Madhura",
     "Deepana, Rasayana, Kasahara (relieves cough), Shwasahara",
     "Pippali is the dried fruit spike of a creeper. It is used for cough, asthma and poor "
     "digestion. In Pippali rasayana the dose is slowly increased and then decreased over "
     "several days. Piperine gives it its sharp taste.",
     "Trikatu churna, Pippali rasayana, Pippalyasava"),
    ("Jatamansi", "Nardostachys jatamansi (Caprifoliaceae)", "Rhizome",
     "Tikta, Kashaya, Madhura", "Laghu, Snigdha", "Sheeta", "Katu",
     "Nidrajanana (promotes sleep), Medhya, Bhutaghna",
     "Jatamansi grows at high altitudes in the Himalayas and its hairy rhizome is fragrant. "
     "It is used for insomnia, anxiety and mental restlessness. It is now considered "
     "threatened because of over-harvesting.",
     "Mamsyadi kwatha"),
    ("Vacha", "Acorus calamus (Acoraceae)", "Rhizome",
     "Katu, Tikta", "Laghu, Tikshna", "Ushna", "Katu",
     "Medhya, Vakpradha (improves speech), Vamaka (induces vomiting in high dose)",
     "Vacha literally means 'speech'. In small doses it is given to children to improve "
     "speech and memory, and it is used in epilepsy and loss of consciousness. Beta-asarone, "
     "found in its rhizome, is a reason why the dose must be controlled.",
     "Saraswata churna, Vachadi churna"),
    ("Shankhapushpi", "Convolvulus pluricaulis (Convolvulaceae)", "Whole plant",
     "Kashaya, Tikta", "Snigdha, Picchila", "Sheeta", "Madhura",
     "Medhya, Manasrogahara (useful in mental disorders), Nidrajanana",
     "Shankhapushpi gets its name from its conch-shaped flowers. It is one of the Medhya "
     "Rasayanas and is used for poor memory, anxiety and sleeplessness. It is commonly "
     "given as a syrup or in ghee.",
     "Brahmi ghrita (as an ingredient), Shankhapushpi panaka"),
]


class Booklet(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120)
            self.cell(0, 8, "Medicinal Plants of Ayurveda - SIKER 2026 teaching sample", align="R")
            self.ln(10)
            self.set_text_color(0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")
        self.set_text_color(0)


def build(out: Path):
    pdf = Booklet()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Medicinal Plants of Ayurveda", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, "Short monographs - SIKER 2026 teaching sample", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.multi_cell(0, 6, INTRO, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    for (name, bot, part, rasa, guna, virya, vipaka, karma, desc, forms) in MONOGRAPHS:
        if pdf.get_y() > 220:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 9, name, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10.5)
        for label, value in [("Botanical name", bot), ("Part used", part),
                             ("Rasa (taste)", rasa), ("Guna (qualities)", guna),
                             ("Virya (potency)", virya), ("Vipaka", vipaka),
                             ("Karma (actions)", karma)]:
            pdf.multi_cell(0, 5.5, f"**{label}:** {value}", markdown=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        pdf.multi_cell(0, 5.5, desc, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        pdf.multi_cell(0, 5.5, f"**Classical formulations:** {forms}", markdown=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

    pdf.output(str(out))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "ayurveda_plants.pdf"
    out.parent.mkdir(exist_ok=True)
    build(out)
    print(f"wrote {out}")
