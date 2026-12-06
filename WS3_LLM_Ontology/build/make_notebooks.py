"""
Generates the two Colab notebooks for SIKER 2026 WS3:
  WS3_Tutorial.ipynb  - the hands-on session (Parts 0-5)
  WS3_Template.ipynb  - "build your own prototype" template

Run:  .venv/bin/python build/make_notebooks.py
REPO = raw-file address of this folder on GitHub (change the branch to main after merging).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://raw.githubusercontent.com/CLC-Lab-IIITK/SIKER2026/ws3-llm-ontology/WS3_LLM_Ontology"

EXAMPLES_SRC = (ROOT / "build" / "examples.py").read_text().split('"""', 2)[2].strip()


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text, form=False):
    c = nbf.v4.new_code_cell(text.strip())
    if form:
        c.metadata["cellView"] = "form"
    return c


SETUP = f'''
#@title ▶️ Setup - click the play button and wait about 1 minute
REPO = "{REPO}"
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    print("⏳ Installing libraries...")
    import subprocess   # pip's warnings about Colab's other libraries are hidden; only a real failure is shown
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdflib", "chromadb", "pypdf", "gradio",
                        "google-genai", "sentence-transformers"], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:])
        raise SystemExit("❌ Installing the libraries failed. Check the internet connection and run this cell again.")
    os.makedirs("data", exist_ok=True)
    if "CHANGE-ME" not in REPO:   # download the course files from GitHub
        !wget -q -N {{REPO}}/siker_helpers.py
        !wget -q -N -P data {{REPO}}/data/ayurveda_sample.owl {{REPO}}/data/ayurveda_plants.pdf {{REPO}}/data/day1_plant_information.rdf
    for f in ("ayurveda_sample.owl", "ayurveda_plants.pdf", "day1_plant_information.rdf"):   # files uploaded by hand
        if os.path.exists(f) and not os.path.exists(f"data/{{f}}"):
            os.rename(f, f"data/{{f}}")
    if not os.path.exists("siker_helpers.py"):
        raise SystemExit("❌ siker_helpers.py not found. Upload it with the 📁 folder icon on the left.")
import warnings; warnings.filterwarnings("ignore")
from siker_helpers import *
print("✅ Setup complete - you can continue")
'''

# =============================================================================
# Tutorial notebook
# =============================================================================
tutorial = [
    md("""
# 🌿 Integrating LLMs and Ontologies for Evidence-Based Knowledge Extraction
### SIKER 2026 · WS3 hands-on notebook · IIIT Kottayam

**Goal:** by the end of this session you will have built a **chatbot that answers questions about
medicinal plants using facts from an ontology**, and you will know how to build one for your own topic.

| Part | What you will do | Time |
|---|---|---|
| 0 | Setup | 10 min |
| 1 | Talk to an LLM, try prompting, see hallucination | 15 min |
| 2 | Vector RAG: answer questions from a PDF | 20 min |
| 3 | Graph RAG: answer questions from an ontology | 40 min |
| 4 | Build a chatbot web app | 15 min |
| 5 | Your own prototype | 10 min |

**How to use this notebook:** click the ▶️ button on the left of each grey cell, one by one, from top
to bottom. You do not need to know Python. Cells marked **✏️ Try it** are for you to change and re-run.
"""),
    md("""
---
## Part 0 · Setup

**Step 1 - Make your own copy:** click **File → Save a copy in Drive**. Work in that copy.

**Step 2 - Add your Gemini API key:**
1. Click the 🔑 **key icon** on the left side bar (*Secrets*).
2. Click **Add new secret**. Name: `GEMINI_API_KEY` · Value: paste your key.
3. Switch on **Notebook access**.

*(No key yet? Open [aistudio.google.com/apikey](https://aistudio.google.com/apikey), sign in with Google and
click **Create API key**.)*

**Step 3 - Run the setup cell below.**
"""),
    code(SETUP, form=True),
    code("setup_llm()   # connects to Gemini using your key"),

    # ---------------------------------------------------------------- Part 1
    md("""
---
## Part 1 · Talking to an LLM

A **Large Language Model (LLM)** is a program trained on huge amounts of text. Given some text (a *prompt*),
it predicts a good continuation. That is how it "answers" questions.

### 1.1 A small model running inside Colab *(instructor demo)*
This model is downloaded from **Hugging Face** and runs on this Colab machine. It is free and private, but
small (1.5 billion parameters). *Needs a GPU: Runtime → Change runtime type → T4 GPU. You can skip this cell.*
"""),
    code('''
small_model = load_small_model("Qwen/Qwen2.5-1.5B-Instruct")
print(ask_small_model(small_model, "What is Tulsi used for in Ayurveda?"))
'''),
    md("""
### 1.2 A large model through an API: Gemini
Gemini runs on Google's servers; we send the question over the internet and get the answer back.
It is much larger, so the answers are usually better.
"""),
    code('''
answer = ask_llm("What is Tulsi used for in Ayurveda?")
show(answer)
'''),
    md("""
### 1.3 Prompting: how you ask matters
A **system prompt** sets the role and style. Compare the answer below with the one above.
"""),
    code('''
answer = ask_llm(
    "What is Tulsi used for?",
    system="You are an Ayurveda teacher. Answer in 2 short sentences for a school student.",
)
show(answer)
'''),
    md("""
**Few-shot prompting:** show the model a few examples of what you want, and it follows the pattern.
Here we ask it to **extract structured facts** from a sentence. (Remember this: Graph RAG uses the same trick.)
"""),
    code('''
prompt = """Extract the plant, the part used and the use, as: Plant | Part | Use

Sentence: The root of Ashwagandha is given for stress.
Answer: Ashwagandha | Root | Stress

Sentence: Neem bark decoction is used in fever.
Answer: Neem | Bark | Fever

Sentence: Fresh juice of Brahmi leaves is given to improve memory.
Answer:"""
show(ask_llm(prompt))
'''),
    md("""
✏️ **Try it:** change the system prompt in 1.3 (e.g. *"Answer in Malayalam"* or *"Answer as a table"*) and run it again.

### 1.4 The problem: hallucination
LLMs always produce an answer, even when they do not know. Ask for precise facts and look closely:
"""),
    code('''
show(ask_llm("List all phytochemicals of Tulsi recorded in the IMPPAT database, with their IMPPAT IDs."))
'''),
    md("""
Look closely at the answer. The model may **invent IMPPAT IDs**, or it may say it has no access to IMPPAT
and still give a list, sometimes with a **made-up website address** (the real IMPPAT is at
`cb.imsc.res.in/imppat`). Run the cell again and the answer can change.
Either way, **we cannot check where the answer came from**.
For research, healthcare or teaching we need answers **based on evidence**.

💡 **Solution: Retrieval-Augmented Generation (RAG)** - first *retrieve* trusted facts, then *augment*
the prompt with them, then let the LLM *generate* an answer from those facts only.
"""),

    # ---------------------------------------------------------------- Part 2
    md("""
---
## Part 2 · Vector RAG: answering from a PDF

```
PDF → split into chunks → embed (turn into numbers) → store in vector DB
                                                              ↓
Question → embed → find closest chunks → add them to the prompt → LLM answers
```
We use a short PDF with descriptions of 15 Ayurvedic plants.

### 2.1 Load the PDF
"""),
    code('''
text = load_pdf("data/ayurveda_plants.pdf")
print(text[:600])
'''),
    md("""
### 2.2 Split into chunks
An LLM prompt cannot hold whole books, and smaller pieces are easier to match with a question.
Chunks **overlap** a little so that sentences cut at the border are not lost.
"""),
    code('''
chunks = make_chunks(text, chunk_size=700, overlap=150)
print(chunks[3])
'''),
    md("""
### 2.3 Embeddings: turning meaning into numbers
An **embedding model** turns text into a list of numbers. Texts with **similar meaning** get **similar numbers**,
even if they use different words.
"""),
    code('''
show_embedding("Tulsi is used for cough")
similarity("Tulsi is used for cough", "Holy basil helps with a cold")
similarity("Tulsi is used for cough", "The train leaves at 5 pm")
'''),
    md("""
### 2.4 Store all chunks in a vector database
**ChromaDB** embeds every chunk and stores the numbers so we can search them quickly.
"""),
    code("db = build_vector_db(chunks)"),
    md("### 2.5 Retrieve: find the chunks closest to a question"),
    code('search_pdf(db, "Which plant is good for the voice?")'),
    md("### 2.6 Augment and generate: the LLM answers using only those chunks"),
    code('ask_pdf(db, "Which plant is good for the voice?")'),
    md("""
✏️ **Try it:** ask your own question, e.g. *"Which plants are Medhya Rasayanas?"* or
*"What is Triphala made of?"*. You can also upload your own PDF (📁 folder icon on the left) and
re-run 2.1-2.4 with its file name.
"""),
    code('ask_pdf(db, "Which plants are Medhya Rasayanas?")'),
    md("""
### 2.7 Where vector RAG struggles
Vector RAG only sees the **3 most similar chunks**. Questions that need **exact lists, counts or
connections across many plants** are hard:
"""),
    code('ask_pdf(db, "Which plants contain quercetin? List all of them.")'),
    md("""
The PDF does not list every compound, and even when facts are spread over many pages, only a few chunks are retrieved.
👉 For this kind of question we need **structured knowledge**: an **ontology**.
"""),

    # ---------------------------------------------------------------- Part 3
    md("""
---
## Part 3 · Graph RAG: answering from an ontology

Yesterday you built an ontology in Protégé. In an ontology, knowledge is stored as **facts**:
*Tulsi → hasPhytochemical → Eugenol*. A query language called **SPARQL** can search these facts exactly.

```
Question → LLM writes a SPARQL query → query runs on the ontology → facts
                                                                     ↓
                                     LLM writes the answer using only these facts
```

### 3.1 Load and check the ontology
We use a sample IMPPAT-style ontology (15 plants, their phytochemicals, parts and uses).
"""),
    code('''
ONTOLOGY_FILE = "data/ayurveda_sample.owl"
g = load_ontology(ONTOLOGY_FILE)
check_ontology(g)
'''),
    code('show_items(g, "Plant")'),
    md("""
✏️ **Try it with your Day 1 ontology:** upload your `.owl` file (📁 folder icon on the left), put its name
below and run. *(Desktop Protégé: File → Save as → RDF/XML Syntax. WebProtégé: Home → your project's menu →
Download → RDF/XML; you can upload the downloaded .zip as it is.)*
"""),
    code('''
# my_g = load_ontology("my_ontology.owl")
# check_ontology(my_g)
'''),
    md("""
### 3.2 Searching the ontology yourself with SPARQL
You do **not** need to learn SPARQL today, the LLM will write it. But let's see what one looks like.
This query asks: *"Which phytochemicals are found in Tulsi?"*
"""),
    code('''
query = """
SELECT ?phytochemical WHERE {
  ?plant rdfs:label "Tulsi" .
  ?plant ay:hasPhytochemical ?p .
  ?p rdfs:label ?phytochemical .
}
"""
run_sparql(g, query)
'''),
    md("✏️ **Try it:** change `\"Tulsi\"` to `\"Neem\"` or `\"Amalaki\"` and run again."),
    md("""
### 3.3 What the LLM is told about the ontology
To write correct queries, the LLM needs to know the ontology's **schema**: its classes, relations and names.
This text is created automatically from the file:
"""),
    code("print(get_schema(g))"),
    md("""
### 3.4 Few-shot examples
Just like in Part 1.3, a few example *question → SPARQL* pairs help the LLM write correct queries.
"""),
    code(EXAMPLES_SRC),
    md("### 3.5 Graph RAG in action\nWatch the three steps: the query, the facts found, and the final answer."),
    code('''
setup_graph_rag(g, examples=EXAMPLES, topic="Ayurveda and medicinal plants")
ask_ontology("Which plants contain quercetin?")
'''),
    code('ask_ontology("Which plants are used for memory loss, and which part of each plant is used?")'),
    code('ask_ontology("Which chemical class does curcumin belong to, and which other compounds are in that class?")'),
    md("""
✏️ **Try it:** ask your own question. Some ideas: *"How many phytochemicals does Ashwagandha have?"*,
*"Which plants share compounds with Brahmi?"*, *"Which plants of the Zingiberaceae family are in the ontology?"*

If the first query fails or finds nothing, the system **automatically sends the error back to the LLM** to
fix the query (up to 2 times).
"""),
    code('ask_ontology("Which plants share compounds with Brahmi?")'),
    md("""
### 3.6 Comparing: LLM alone vs PDF RAG vs Graph RAG
"""),
    code('compare("Which plants contain quercetin?", pdf_db=db)'),
    code('compare("How is Brahmi described in Ayurveda, and in which formulations is it used?", pdf_db=db)'),
    md("""
| | 📄 PDF RAG | 🕸️ Graph RAG |
|---|---|---|
| Source | Unstructured text | Structured facts (ontology) |
| Good at | Descriptions, explanations | Exact lists, counts, connections |
| Weak at | Lists across many pages, counting | Anything not in the ontology |

**Graph RAG is only as good as the ontology.** This is why careful knowledge representation matters.
"""),

    # ---------------------------------------------------------------- Part 4
    md("""
---
## Part 4 · A chatbot web app with Gradio

**Gradio** turns a Python function into a web page. Our Graph RAG function is the *brain*;
Gradio gives it a *face*. The whole UI is 3 lines:
"""),
    code('''
import gradio as gr

def chat(message, history):
    return ask_ontology(message, show_steps=False)

gr.ChatInterface(fn=chat, title="🌿 Ayurveda Assistant").launch(share=True)
'''),
    md("""
Open the **public link** (`https://....gradio.live`) on your phone! It works while this notebook is running
(the link is temporary: it stops when the notebook stops, and after about a week at most).

A nicer version with example buttons and a *"How I searched"* section:
"""),
    code('''
launch_chatbot(
    title="🌿 Ayurveda Knowledge Assistant",
    examples=["Which plants contain quercetin?",
              "Which plants are used for fever?",
              "What are the phytochemicals of Ashwagandha?"],
)
'''),

    # ---------------------------------------------------------------- Part 5
    md("""
---
## Part 5 · Your own prototype

### 5.1 From Day 1 to Day 2: the same code on the Day 1 ontology
Yesterday you built an ontology from the **IMPPAT plant dataset** in WebProtégé / Protégé
(plants, families, common names, synonyms, systems of medicine).
Let's ask it questions with **exactly the same Graph RAG code**, and this time with **no examples** at all:
the LLM only sees the schema of the ontology.
"""),
    code('''
day1 = load_ontology("data/day1_plant_information.rdf")
check_ontology(day1)
setup_graph_rag(day1, examples=[], topic="medicinal plants from IMPPAT (Day 1 ontology)")
ask_ontology("Which systems of medicine use Abrus precatorius?")
'''),
    md("""
✏️ **Try it:** *"What is the family of Abelmoschus esculentus?"* or *"What are the synonymous names of Abrus precatorius?"*
"""),
    code('ask_ontology("What is the family of Abelmoschus esculentus?")'),
    md("""
### 5.2 Now your own ontology
Open the **template notebook** (link shared by the instructor). You only edit **one cell**:

```python
ONTOLOGY_FILE = "my_ontology.owl"        # your ontology from Protégé
TOPIC         = "Siddha formulations"    # what your knowledge base is about
CHATBOT_TITLE = "My Knowledge Assistant"
SAMPLE_QUESTIONS = ["...", "...", "..."] # questions your chatbot should answer
```
Then **Runtime → Run all** and you get your own chatbot link.

**Tips for a good prototype**
1. **Give every individual a readable label** (rdfs:label) in Protégé.
2. **Add relations between individuals**: Graph RAG needs links, not just class hierarchies.
3. **Test 5-10 real questions.** When an answer is correct, save it as an example with `keep_example()`.
4. If an answer is wrong, check whether the fact is really in the ontology (Part 3.2).

🙏 Thank you, and happy SIKER!
"""),
]

# =============================================================================
# Template notebook
# =============================================================================
template = [
    md("""
# 🛠️ My Knowledge Assistant: Graph RAG template
### SIKER 2026 · WS3

Build a chatbot for **your own ontology** in 4 steps. You only need to edit **Step 2**.

**Before you start:** File → Save a copy in Drive, and add your `GEMINI_API_KEY` in 🔑 Secrets
(left side bar, switch on *Notebook access*).
"""),
    md("## Step 1 · Setup *(just run)*"),
    code(SETUP, form=True),
    code("setup_llm()"),
    md("""
## Step 2 · ✏️ Edit here
1. Upload your ontology using the 📁 folder icon on the left (save it from Protégé as **RDF/XML**;
   a WebProtégé **.zip** download can be uploaded as it is).
2. Change the values below.
"""),
    code('''
ONTOLOGY_FILE = "data/ayurveda_sample.owl"   # ✏️ your file name, e.g. "my_ontology.owl"
TOPIC = "Ayurveda and medicinal plants"      # ✏️ what your knowledge base is about
CHATBOT_TITLE = "🌿 My Knowledge Assistant"  # ✏️ title shown on the chatbot page
SAMPLE_QUESTIONS = [                         # ✏️ 3-5 questions your chatbot should answer
    "Which plants contain quercetin?",
    "Which plants are used for fever?",
    "How many phytochemicals does Neem have?",
]
'''),
    md("## Step 3 · Check the ontology and test your questions *(just run)*"),
    code('''
g = load_ontology(ONTOLOGY_FILE)
check_ontology(g)
setup_graph_rag(g, topic=TOPIC)
for q in SAMPLE_QUESTIONS:
    ask_ontology(q)
'''),
    md("""
**Improve the answers (optional).** Ask a question below. If the answer is **correct**, run `keep_example()`:
the question and its SPARQL are saved as an example, which helps the LLM with similar questions.
"""),
    code('''
ask_ontology("✏️ type a question here")
'''),
    code("keep_example()   # run only if the answer above was correct"),
    md("## Step 4 · Launch your chatbot *(just run)*\nOpen the public link on any device."),
    code('''
launch_chatbot(title=CHATBOT_TITLE, description=f"Answers about {TOPIC}, from my ontology.",
               examples=SAMPLE_QUESTIONS)
'''),
    md("""
---
### Troubleshooting
| Problem | Fix |
|---|---|
| *No Gemini key found* | 🔑 Secrets → name must be exactly `GEMINI_API_KEY`, *Notebook access* on |
| *OWL/XML format* | Protégé → File → Save as → **RDF/XML Syntax**. WebProtégé: download again and pick **RDF/XML** |
| *Can't find Download in WebProtégé* | It is on the **Home** page: the menu on your project's row → Download |
| *File not found* | Re-upload the file (files are deleted when Colab restarts) and check the name |
| Answer says *could not find* | Check the fact exists in Protégé; check labels; add an example with `keep_example()` |
| *Free limit reached* | Wait one minute, or add a `GROQ_API_KEY` secret as backup |
| Notebook stopped working | Runtime → Restart session, then run all cells again |
"""),
]


def save(cells, name, title):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "colab": {"provenance": [], "name": title},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        # no GPU by default: a full room asking for T4s can fail to connect,
        # and only the instructor demo in Part 1.1 needs one
    }
    out = ROOT / name
    nbf.write(nb, out)
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    save(tutorial, "WS3_Tutorial.ipynb", "WS3_Tutorial.ipynb")
    save(template, "WS3_Template.ipynb", "WS3_Template.ipynb")
