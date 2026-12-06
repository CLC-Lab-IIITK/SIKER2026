"""
siker_helpers.py
================
Helper functions for the SIKER 2026 WS3 notebook:
"Integrating LLMs and Ontologies for evidence-based knowledge extraction".

Participants do not need to read this file. It hides the long code so that the
notebook cells stay short. Everything is grouped by notebook part:

    Part 1  LLMs            setup_llm, ask_llm, load_small_model, ask_small_model
    Part 2  PDF RAG         load_pdf, make_chunks, show_embedding, build_vector_db,
                            search_pdf, ask_pdf
    Part 3  Graph RAG       load_ontology, check_ontology, show_items, run_sparql,
                            get_schema, setup_graph_rag, ask_ontology, compare
    Part 4  UI              launch_chatbot
"""
from __future__ import annotations

import html
import os
import re
import time
import uuid
from collections import Counter

import pandas as pd

try:
    from IPython.display import HTML, Markdown, display
except ImportError:  # running outside Jupyter
    def display(x):
        print(getattr(x, "data", x))

    Markdown = HTML = lambda s: type("D", (), {"data": s})()  # noqa: E731


def show(text: str):
    """Show text as formatted Markdown in the notebook."""
    display(Markdown(text))


# =============================================================================
# Settings
# =============================================================================
CONFIG = {
    "provider": "gemini",                        # "gemini" or "groq"
    "gemini_model": "auto",                      # "auto" = newest Flash-Lite (generous free tier)
    "groq_model": "llama-3.3-70b-versatile",     # backup provider
    "max_wait_seconds": 60,                      # wait this long when rate-limited
}

_state = {"gemini_client": None, "groq_key": None, "gemini_key": None}


class FriendlyError(Exception):
    """An error with a message written for non-programmers."""


def _secret(name: str):
    """Read a key from Colab Secrets (the key icon) or from an environment variable."""
    try:
        from google.colab import userdata  # type: ignore
        try:
            value = userdata.get(name)
            if value:
                return value.strip()
        except Exception:
            pass
    except ImportError:
        pass
    value = os.environ.get(name)
    return value.strip() if value else None


# =============================================================================
# Part 1 - Talking to an LLM
# =============================================================================
def setup_llm(provider: str = None, model: str = None, quiet: bool = False):
    """Connect to the LLM. Keys are read from Colab Secrets:
    GEMINI_API_KEY (main) and, optionally, GROQ_API_KEY (backup)."""
    provider = (provider or CONFIG["provider"]).lower()
    CONFIG["provider"] = provider
    if model:
        CONFIG[f"{provider}_model"] = model

    _state["gemini_key"] = _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")
    _state["groq_key"] = _secret("GROQ_API_KEY")

    if provider == "gemini":
        if not _state["gemini_key"]:
            raise FriendlyError(
                "No Gemini key found.\n"
                "  1. Click the key icon on the left side of Colab (Secrets).\n"
                "  2. Add a secret named GEMINI_API_KEY and paste your key as the value.\n"
                "  3. Switch on 'Notebook access', then run this cell again.")
        from google import genai
        _state["gemini_client"] = genai.Client(api_key=_state["gemini_key"])
        if CONFIG["gemini_model"] == "auto":
            CONFIG["gemini_model"] = _pick_gemini_model()
    elif provider == "groq":
        if not _state["groq_key"]:
            raise FriendlyError("No Groq key found. Add a secret named GROQ_API_KEY.")
    else:
        raise FriendlyError('provider must be "gemini" or "groq"')

    if not quiet:
        backup = " (backup: Groq ready)" if _state["groq_key"] and provider == "gemini" else ""
        print(f"✅ Connected to {provider.title()} - model: {CONFIG[provider + '_model']}{backup}")


def _version(name):
    nums = re.findall(r"\d+(?:\.\d+)?", name.split("/")[-1])
    return float(nums[0]) if nums else 0.0


def _pick_gemini_model() -> str:
    """Choose the newest stable Flash-Lite model this key can use (names change often)."""
    try:
        names = [m.name.split("/")[-1] for m in _state["gemini_client"].models.list()
                 if "generateContent" in (m.supported_actions or [])]
    except Exception as e:  # noqa: BLE001
        if "API_KEY_INVALID" in str(e) or "API key not valid" in str(e):
            raise FriendlyError("Your Gemini key was rejected. Check that you copied the whole "
                                "key with no extra spaces, or create a new key.") from None
        return "gemini-2.5-flash-lite"
    skip = ("image", "preview", "exp", "tts", "audio", "live", "omni")
    for kind in ("flash-lite", "flash"):
        cands = [n for n in names if re.fullmatch(rf"gemini-[\d.]+-{kind}", n)
                 and not any(x in n for x in skip)]
        if cands:
            return max(cands, key=_version)
    return "gemini-2.5-flash-lite"


def _retry_seconds(err_text: str) -> int:
    m = re.search(r"retry(?:Delay)?['\":\s]+in?\s*['\"]?(\d+(?:\.\d+)?)s", err_text, re.I)
    return int(float(m.group(1))) + 1 if m else 20


def _ask_gemini(prompt, system, temperature):
    from google.genai import types
    if _state["gemini_client"] is None:
        setup_llm("gemini", quiet=True)
    resp = _state["gemini_client"].models.generate_content(
        model=CONFIG["gemini_model"],
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system, temperature=temperature),
    )
    return (resp.text or "").strip()


def _ask_groq(prompt, system, temperature):
    import requests
    if not _state["groq_key"]:
        _state["groq_key"] = _secret("GROQ_API_KEY")
    if not _state["groq_key"]:
        raise FriendlyError("No Groq key found. Add a secret named GROQ_API_KEY.")
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {_state['groq_key']}"},
        json={"model": CONFIG["groq_model"], "messages": messages, "temperature": temperature},
        timeout=60,
    )
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"].strip()


def ask_llm(prompt: str, system: str = None, temperature: float = 0.3) -> str:
    """Send a prompt to the LLM and return its answer as text.
    Waits and retries automatically when the free-tier limit is hit,
    and switches to Groq if a Groq key is available."""
    for attempt in range(3):
        provider = CONFIG["provider"]
        try:
            if provider == "groq":
                return _ask_groq(prompt, system, temperature)
            return _ask_gemini(prompt, system, temperature)
        except FriendlyError:
            raise
        except Exception as e:  # noqa: BLE001
            text = str(e)
            limited = "429" in text or "RESOURCE_EXHAUSTED" in text or "rate" in text.lower()
            if "API_KEY_INVALID" in text or "API key not valid" in text or "401" in text[:5]:
                raise FriendlyError(
                    f"Your {provider.title()} key was rejected. Check that you copied the whole "
                    "key with no extra spaces, or create a new key.") from None
            if "404" in text and "model" in text.lower():
                raise FriendlyError(
                    f"The model '{CONFIG[provider + '_model']}' was not found. Ask the instructor "
                    "for the current model name and set it with setup_llm(model=...).") from None
            if limited:
                if "PerDay" in text or "per day" in text.lower():
                    wait = None
                else:
                    wait = _retry_seconds(text)
                if provider == "gemini" and _state["groq_key"] and (wait is None or attempt > 0):
                    print("⚠️ Gemini free limit reached - switching to the Groq backup.")
                    CONFIG["provider"] = "groq"
                    continue
                if wait is None:
                    raise FriendlyError(
                        "You have used today's free Gemini requests. Add a GROQ_API_KEY secret "
                        "and run setup_llm('groq'), or use a classmate's notebook.") from None
                wait = min(wait, CONFIG["max_wait_seconds"])
                print(f"⏳ Free-tier limit per minute reached. Waiting {wait} seconds...")
                time.sleep(wait)
                continue
            if attempt < 2 and ("500" in text or "503" in text or "timeout" in text.lower()):
                time.sleep(3)
                continue
            raise FriendlyError(f"The LLM call failed: {text[:300]}") from None
    raise FriendlyError("The LLM is busy right now. Please wait a minute and try again.")


def load_small_model(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    """Download a small open model from Hugging Face and load it into this Colab machine.
    No Hugging Face account is needed for this model."""
    import torch
    from transformers import pipeline
    device = "GPU" if torch.cuda.is_available() else "CPU (slow - use Runtime > Change runtime type > T4 GPU)"
    print(f"⏳ Downloading {model_name} ... (first time takes about a minute)")
    pipe = pipeline("text-generation", model=model_name, torch_dtype="auto", device_map="auto")
    n_params = sum(p.numel() for p in pipe.model.parameters()) / 1e9
    print(f"✅ Loaded {model_name} - {n_params:.1f} billion parameters, running on {device}")
    return pipe


def ask_small_model(pipe, question: str, max_new_tokens: int = 200) -> str:
    """Ask the small local model a question."""
    messages = [{"role": "user", "content": question}]
    out = pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()


# =============================================================================
# Part 2 - Vector RAG with a PDF
# =============================================================================
def load_pdf(path: str) -> str:
    """Read all the text from a PDF file."""
    from pypdf import PdfReader
    if not os.path.exists(path):
        raise FriendlyError(f"File not found: {path}. Upload it using the folder icon on the left.")
    reader = PdfReader(path)
    pages = [p.extract_text() or "" for p in reader.pages]
    text = "\n".join(pages)
    print(f"✅ Read {len(pages)} pages, {len(text):,} characters")
    if len(text.strip()) < 50:
        print("⚠️ Very little text found. A scanned PDF (images only) cannot be read this way.")
    return text


def make_chunks(text: str, chunk_size: int = 700, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks of about `chunk_size` characters.
    Chunks end at word boundaries; neighbouring chunks share `overlap` characters."""
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    chunks, current = [], []
    for w in words:
        current.append(w)
        if len(" ".join(current)) >= chunk_size:
            chunks.append(" ".join(current))
            # keep the last `overlap` characters' worth of words
            keep, size = [], 0
            for word in reversed(current):
                size += len(word) + 1
                if size > overlap:
                    break
                keep.insert(0, word)
            current = keep
    if current and (not chunks or " ".join(current) not in chunks[-1]):
        chunks.append(" ".join(current))
    print(f"✅ Made {len(chunks)} chunks (about {chunk_size} characters each, {overlap} overlap)")
    return chunks


_embedder = {}


def _get_embedder(model_name="all-MiniLM-L6-v2"):
    if model_name not in _embedder:
        from sentence_transformers import SentenceTransformer
        _embedder[model_name] = SentenceTransformer(model_name)
    return _embedder[model_name]


def show_embedding(text: str, model_name: str = "all-MiniLM-L6-v2"):
    """Show what an embedding looks like: a list of numbers that captures meaning."""
    vec = _get_embedder(model_name).encode(text)
    preview = ", ".join(f"{v:.3f}" for v in vec[:8])
    print(f'Text: "{text}"\nEmbedding: {len(vec)} numbers -> [{preview}, ...]')
    return vec


def similarity(text1: str, text2: str, model_name: str = "all-MiniLM-L6-v2") -> float:
    """How similar in meaning are two texts? (1.0 = same meaning, 0 = unrelated)"""
    from sentence_transformers import util
    m = _get_embedder(model_name)
    score = float(util.cos_sim(m.encode(text1), m.encode(text2)))
    print(f"{score:.2f}  <-  '{text1}'  vs  '{text2}'")
    return score


def build_vector_db(chunks: list[str], model_name: str = "all-MiniLM-L6-v2"):
    """Embed every chunk and store it in a ChromaDB vector database (in memory)."""
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    client = chromadb.EphemeralClient()
    ef = SentenceTransformerEmbeddingFunction(model_name=model_name)
    db = client.create_collection(name=f"pdf_{uuid.uuid4().hex[:8]}", embedding_function=ef)
    db.add(documents=chunks, ids=[f"chunk_{i}" for i in range(len(chunks))])
    print(f"✅ Stored {db.count()} chunks in the vector database")
    return db


def _search(db, question: str, k: int = 3, show_results: bool = True) -> list[str]:
    res = db.query(query_texts=[question], n_results=k)
    docs, dists = res["documents"][0], res["distances"][0]
    if show_results:
        out = [f"**Question:** {question}\n"]
        for i, (d, dist) in enumerate(zip(docs, dists), 1):
            out.append(f"**Match {i}** (distance {dist:.2f}, lower = closer)\n> {d}\n")
        show("\n".join(out))
    return docs


def search_pdf(db, question: str, k: int = 3, show_results: bool = True):
    """Find the k chunks whose meaning is closest to the question.
    Shows them; returns them only with show_results=False (so Colab doesn't print them twice)."""
    docs = _search(db, question, k, show_results)
    return None if show_results else docs


PDF_RAG_SYSTEM = (
    "You are a helpful Ayurveda assistant. Answer the question using ONLY the context "
    "passages provided. If the context does not contain the answer, say "
    "\"I could not find this in the document.\" Keep the answer short and clear."
)


def ask_pdf(db, question: str, k: int = 3, show_steps: bool = True):
    """PDF RAG: retrieve the k best chunks, add them to the prompt, and generate an answer."""
    docs = _search(db, question, k=k, show_results=show_steps)
    context = "\n\n".join(f"[Passage {i}] {d}" for i, d in enumerate(docs, 1))
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    answer = ask_llm(prompt, system=PDF_RAG_SYSTEM, temperature=0.2)
    if show_steps:
        show(f"**Answer:** {answer}")
        return None   # already shown; returning it would make Colab print it twice
    return answer


# =============================================================================
# Part 3 - Graph RAG with an ontology
# =============================================================================
from rdflib import OWL, RDF, RDFS, BNode, Graph, Literal, URIRef  # noqa: E402

SKOS_PREF = URIRef("http://www.w3.org/2004/02/skos/core#prefLabel")
_STANDARD_NS = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                "http://www.w3.org/2000/01/rdf-schema#",
                "http://www.w3.org/2002/07/owl#",
                "http://www.w3.org/2001/XMLSchema#",
                "http://www.w3.org/2004/02/skos/core#")


def _unzip_ontology(path: str) -> str:
    """WebProtégé downloads a .zip: take the ontology file out of it."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".owl", ".rdf", ".ttl", ".xml", ".n3", ".nt", ".jsonld"))
                 and not n.startswith("__MACOSX")]
        if not names:
            raise FriendlyError(f"No ontology file (.owl / .rdf / .ttl) found inside {os.path.basename(path)}.")
        if len(names) > 1:
            print(f"ℹ️ The zip has {len(names)} files, using {names[0]}")
        out_dir = os.path.splitext(path)[0] + "_unzipped"
        z.extract(names[0], out_dir)
    print(f"📦 Unzipped {os.path.basename(path)} -> {names[0]}")
    return os.path.join(out_dir, names[0])


def load_ontology(path: str) -> Graph:
    """Load an ontology file (.owl / .rdf / .ttl, or the .zip that WebProtégé downloads)."""
    if not os.path.exists(path):
        raise FriendlyError(f"File not found: {path}. Upload it using the folder icon on the left.")
    if path.lower().endswith(".zip"):
        path = _unzip_ontology(path)
    if os.path.isdir(path):   # the unzipped folder was given instead of the file inside it
        found = sorted(os.path.join(root, f) for root, _, files in os.walk(path) for f in files
                       if f.lower().endswith((".owl", ".rdf", ".ttl", ".xml", ".n3", ".nt", ".jsonld")))
        if not found:
            raise FriendlyError(f"{path} is a folder with no ontology file (.owl / .rdf / .ttl) inside.")
        print(f"📂 {os.path.basename(path)} is a folder, using the file inside it: {os.path.basename(found[0])}")
        path = found[0]
    with open(path, "rb") as f:
        head = f.read(2000).decode("utf-8", "ignore")
    if re.search(r"<Ontology\b", head) and "<rdf:RDF" not in head:
        raise FriendlyError(
            "This file is in OWL/XML format, which Python cannot read.\n"
            "In Protégé: File > Save as... > choose 'RDF/XML Syntax' (or Turtle), then upload again.")
    g = Graph()
    for fmt in ("xml", "turtle", "json-ld", "nt", "n3"):
        try:
            g.parse(path, format=fmt)
            break
        except Exception:  # noqa: BLE001
            g = Graph()
    else:
        raise FriendlyError(
            "Could not read this file. In Protégé use File > Save as... > 'RDF/XML Syntax'.")
    print(f"✅ Loaded {os.path.basename(path)} - {len(g):,} facts (triples)")
    added = _add_missing_labels(g)
    if added:
        print(f"ℹ️ {added} items had no label (rdfs:label); readable names were made from their IRIs.")
    return g


def _add_missing_labels(g: Graph) -> int:
    """Give every class, property and individual without a label a readable one
    made from its IRI ('Smriti_bhramsha' -> 'Smriti bhramsha'). Only in memory."""
    from urllib.parse import unquote
    things = set()
    for kind in (OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty,
                 OWL.NamedIndividual):
        things |= set(g.subjects(RDF.type, kind))
    for c in list(things):
        things |= set(g.subjects(RDF.type, c))
    added = 0
    for t in things:
        if (isinstance(t, URIRef) and not str(t).startswith(_STANDARD_NS)
                and g.value(t, RDFS.label) is None and g.value(t, SKOS_PREF) is None):
            name = unquote(re.split(r"[#/]", str(t).rstrip("/#"))[-1]).replace("_", " ").strip()
            if name and not re.fullmatch(r"[A-Za-z0-9]{20,}", name):  # skip random WebProtégé IDs
                g.add((t, RDFS.label, Literal(name)))
                added += 1
    return added


def label(g: Graph, node) -> str:
    """Human-readable name of a node: its rdfs:label, else the end of its IRI."""
    if isinstance(node, Literal):
        return str(node)
    for p in (RDFS.label, SKOS_PREF):
        lbl = g.value(node, p)
        if lbl is not None:
            return str(lbl)
    s = str(node)
    return re.split(r"[#/]", s.rstrip("/#"))[-1]


def _user_classes(g):
    classes = set(g.subjects(RDF.type, OWL.Class)) | set(g.subjects(RDF.type, RDFS.Class))
    return sorted((c for c in classes if isinstance(c, URIRef) and not str(c).startswith(_STANDARD_NS)),
                  key=lambda c: label(g, c).lower())


def _instances(g, cls):
    return sorted({s for s in g.subjects(RDF.type, cls) if isinstance(s, URIRef)},
                  key=lambda s: label(g, s).lower())


def _properties(g, kind):
    return sorted({p for p in g.subjects(RDF.type, kind) if isinstance(p, URIRef)},
                  key=lambda p: label(g, p).lower())


def check_ontology(g: Graph):
    """Print a health check of the ontology: what is inside and possible problems."""
    classes = _user_classes(g)
    obj_props = _properties(g, OWL.ObjectProperty)
    data_props = _properties(g, OWL.DatatypeProperty)
    rows = [(label(g, c), len(_instances(g, c))) for c in classes]
    n_ind = len({s for c in classes for s in _instances(g, c)})

    print(f"📦 Classes:              {len(classes)}")
    print(f"🔗 Relations (object):   {len(obj_props)}  -> {', '.join(label(g, p) for p in obj_props) or '-'}")
    print(f"🏷️  Attributes (data):    {len(data_props)}  -> {', '.join(label(g, p) for p in data_props) or '-'}")
    print(f"🌿 Individuals:          {n_ind}")
    print(f"📄 Total facts:          {len(g):,}\n")
    if rows:
        display(pd.DataFrame(rows, columns=["Class", "Number of individuals"]))

    problems = []
    if not classes:
        problems.append("No classes found. Did you save the right file?")
    if not obj_props:
        problems.append("No relations (object properties). Graph RAG needs relations between things.")
    if classes and n_ind == 0:
        problems.append("No individuals. Add individuals (e.g. Tulsi) in Protégé's 'Individuals' tab.")
    empty = [r[0] for r in rows if r[1] == 0]
    if empty and n_ind:
        problems.append(f"Classes with no individuals: {', '.join(empty[:8])}")
    unlabeled = [s for c in classes for s in _instances(g, c) if g.value(s, RDFS.label) is None]
    if unlabeled and re.search(r"[0-9A-Za-z]{10,}$", str(unlabeled[0])):
        problems.append("Some individuals have no rdfs:label and their IRIs look random. "
                        "Add labels in Protégé so the chatbot can find them by name.")
    used_props = Counter(p for _, p, _ in g if p in set(obj_props))
    unused = [label(g, p) for p in obj_props if used_props[p] == 0]
    if unused:
        problems.append(f"Relations defined but never used: {', '.join(unused)}")
    print()
    if problems:
        for p in problems:
            print("⚠️ " + p)
    else:
        print("✅ Ontology looks good for Graph RAG!")


def _find_class(g, name):
    for c in _user_classes(g):
        if name.lower() in (label(g, c).lower(), re.split(r"[#/]", str(c))[-1].lower()):
            return c
    raise FriendlyError(f"No class called '{name}'. Classes are: "
                        + ", ".join(label(g, c) for c in _user_classes(g)))


def show_items(g: Graph, class_name: str) -> None:
    """List the names of all individuals of a class, e.g. show_items(g, "Plant")."""
    names = [label(g, s) for s in _instances(g, _find_class(g, class_name))]
    print(f"{class_name} ({len(names)}): " + ", ".join(names))


def _prefixes(g: Graph) -> dict[str, str]:
    """Prefix -> namespace for the ontology's own namespaces plus standard ones."""
    prefixes = {"rdf": str(RDF), "rdfs": str(RDFS), "owl": str(OWL),
                "xsd": "http://www.w3.org/2001/XMLSchema#"}
    bound = {str(ns): p for p, ns in g.namespaces()}
    used = Counter()
    ontology_iris = set(g.subjects(RDF.type, OWL.Ontology))   # the file's own name, not data
    for s, p, o in g:
        for n in (s, p, o):
            if isinstance(n, URIRef) and n not in ontology_iris:
                m = re.match(r"(.*[#/])[^#/]+$", str(n))
                if m and not m.group(1).startswith(_STANDARD_NS):
                    used[m.group(1)] += 1
    for i, (ns, _) in enumerate([(n, c) for n, c in used.most_common(5) if c >= 3]):
        p = bound.get(ns)
        if not p or p in prefixes or p.startswith("ns") or p == "":
            p = "ont" if i == 0 else f"ont{i + 1}"
        prefixes[p] = ns
    return prefixes


def _add_missing_prefixes(query: str, prefixes: dict[str, str]) -> str:
    declared = {m.lower() for m in re.findall(r"PREFIX\s+([\w-]*):", query, re.I)}
    needed = [p for p in prefixes if p.lower() not in declared and re.search(rf"\b{p}:", query)]
    head = "".join(f"PREFIX {p}: <{prefixes[p]}>\n" for p in needed)
    return head + query


def run_sparql(g: Graph, query: str, readable: bool = True) -> pd.DataFrame:
    """Run a SPARQL query on the ontology and return the result as a table.
    With readable=True, IRIs are replaced by their labels."""
    query = _add_missing_prefixes(query, _prefixes(g))
    result = g.query(query)
    if result.type == "ASK":
        return pd.DataFrame({"answer": ["yes" if result.askAnswer else "no"]})
    cols = [str(v) for v in result.vars]
    rows = [[("" if v is None else (label(g, v) if readable else str(v))) for v in r]
            for r in result]
    return pd.DataFrame(rows, columns=cols)


def _short(g, node, prefixes):
    s = str(node)
    for p, ns in prefixes.items():
        if s.startswith(ns):
            return f"{p}:{s[len(ns):]}"
    return f"<{s}>"


def get_schema(g: Graph, max_examples: int = 150) -> str:
    """Describe the ontology (prefixes, classes, relations, names) as text for the LLM."""
    prefixes = _prefixes(g)
    short = lambda n: _short(g, n, prefixes)  # noqa: E731
    lines = ["PREFIXES:"] + [f"PREFIX {p}: <{ns}>" for p, ns in prefixes.items()]

    lines.append("\nCLASSES (with the names of their individuals):")
    for c in _user_classes(g):
        inst = _instances(g, c)
        names = ", ".join(f'"{label(g, s)}"' for s in inst[:max_examples])
        more = f" ... and {len(inst) - max_examples} more" if len(inst) > max_examples else ""
        lines.append(f'- {short(c)} (label "{label(g, c)}"), {len(inst)} individuals: {names}{more}')

    def describe_prop(p, data=False):
        dom = [short(d) for d in g.objects(p, RDFS.domain)]
        rng = [short(r) for r in g.objects(p, RDFS.range)]
        ex = next(iter(g.subject_objects(p)), None)
        if ex and not dom:
            dom = [short(t) for t in g.objects(ex[0], RDF.type) if t != OWL.NamedIndividual][:1]
        if ex and not rng and not data:
            rng = [short(t) for t in g.objects(ex[1], RDF.type) if t != OWL.NamedIndividual][:1]
        example = f'   e.g. "{label(g, ex[0])}" -> "{label(g, ex[1])}"' if ex else "   (not used yet)"
        return (f'- {short(p)} (label "{label(g, p)}"): '
                f'{"/".join(dom) or "?"} -> {"/".join(rng) or ("literal" if data else "?")}\n{example}')

    lines.append("\nOBJECT PROPERTIES (relations between individuals):")
    lines += [describe_prop(p) for p in _properties(g, OWL.ObjectProperty)]
    data_props = _properties(g, OWL.DatatypeProperty)
    if data_props:
        lines.append("\nDATA PROPERTIES (text or number values):")
        lines += [describe_prop(p, data=True) for p in data_props]
    lines.append("\nEvery class, property and individual has an rdfs:label with its readable name.")
    return "\n".join(lines)


SPARQL_SYSTEM = """You convert questions into SPARQL queries for an ontology.
Rules:
1. Write ONE SPARQL SELECT query. Use only the classes and properties in the schema.
2. Declare every PREFIX you use.
3. Find individuals by their rdfs:label, ignoring case, for example:
     ?plant rdfs:label ?plantName . FILTER(LCASE(STR(?plantName)) = "tulsi")
   Use the exact names listed in the schema (fix the user's spelling if needed).
4. Return readable names (rdfs:label values), not IRIs.
5. Use DISTINCT. For "how many" questions use COUNT(DISTINCT ...).
6. Reply with the query only: no explanation and no markdown."""

ANSWER_SYSTEM = """You are a helpful assistant for {topic}.
Answer the user's question using ONLY the facts retrieved from the knowledge base.
The facts are the result of a database query written for this question. The query
already applied the conditions in the question (for example, a plant name or a
compound), so every row of the result matches those conditions, even when the
condition itself is not repeated in the rows.
If the facts are empty or do not answer the question, reply:
"I could not find this in the knowledge base."
Do not add outside knowledge. Answer in clear, simple sentences.
When there are many items, list them as bullet points."""


def _clean_sparql(text: str) -> str:
    text = re.sub(r"^```(?:sparql)?\s*|\s*```$", "", text.strip(), flags=re.I | re.M).strip()
    m = re.search(r"(PREFIX|SELECT|ASK)\b", text, re.I)
    return text[m.start():].strip() if m else text


class GraphRAG:
    """Question -> SPARQL (LLM) -> facts (ontology) -> answer (LLM)."""

    def __init__(self, g: Graph, examples=None, topic: str = "Ayurveda and medicinal plants",
                 max_retries: int = 2):
        self.g = g
        self.schema = get_schema(g)
        self.examples = examples or []
        self.topic = topic
        self.max_retries = max_retries

    def make_sparql(self, question: str, feedback: str = None, previous: str = None) -> str:
        ex = "\n\n".join(f"Question: {q}\nSPARQL:\n{s.strip()}" for q, s in self.examples)
        prompt = f"SCHEMA:\n{self.schema}\n\n"
        if ex:
            prompt += f"EXAMPLES:\n{ex}\n\n"
        prompt += f"Question: {question}\n"
        if previous:
            prompt += (f"\nYour previous query was:\n{previous}\n"
                       f"Problem: {feedback}\nWrite a corrected query.\n")
        prompt += "SPARQL:"
        return _clean_sparql(ask_llm(prompt, system=SPARQL_SYSTEM, temperature=0))

    def retrieve(self, question: str):
        """Generate and run SPARQL, retrying on errors or empty results."""
        query, feedback, attempts = None, None, []
        for attempt in range(self.max_retries + 1):
            query = self.make_sparql(question, feedback, query)
            try:
                df = run_sparql(self.g, query)
                attempts.append((query, None if len(df) else "no results"))
                if len(df):
                    return query, df, attempts
                feedback = ("The query ran but returned no results. Check the spelling of names "
                            "against the schema, the direction of each relation, and the classes.")
            except Exception as e:  # noqa: BLE001
                err = str(e).split("\n")[0][:300]
                attempts.append((query, err))
                feedback = f"The query failed with this error: {err}"
        return query, pd.DataFrame(), attempts

    def answer(self, question: str) -> dict:
        query, df, attempts = self.retrieve(question)
        facts = df.to_csv(index=False) if len(df) else "(no facts found)"
        if len(df) > 200:
            facts = df.head(200).to_csv(index=False) + f"\n... ({len(df) - 200} more rows)"
        prompt = (f"Question: {question}\n\nDatabase query used:\n{query}\n\n"
                  f"Facts from the knowledge base (query result, CSV):\n{facts}\n\nAnswer:")
        answer = ask_llm(prompt, system=ANSWER_SYSTEM.format(topic=self.topic), temperature=0.2)
        return {"question": question, "sparql": query, "facts": df, "answer": answer,
                "attempts": attempts}


_graph_rag: GraphRAG | None = None


def setup_graph_rag(g: Graph, examples=None, topic: str = "Ayurveda and medicinal plants"):
    """Prepare Graph RAG for this ontology (reads its schema once)."""
    global _graph_rag
    _graph_rag = GraphRAG(g, examples=examples, topic=topic)
    print(f"✅ Graph RAG ready - schema has {len(_graph_rag.schema.splitlines())} lines, "
          f"{len(_graph_rag.examples)} example questions")
    return _graph_rag


def _require_graph_rag():
    if _graph_rag is None:
        raise FriendlyError("Run setup_graph_rag(g, ...) first.")
    return _graph_rag


_last = {}


def keep_example():
    """Save the last ask_ontology() question and its SPARQL as a few-shot example.
    Use it when the answer was correct: it helps the LLM with similar questions."""
    rag = _require_graph_rag()
    if not _last.get("sparql") or not len(_last.get("facts", [])):
        raise FriendlyError("Ask a question with ask_ontology() first, and keep it only "
                            "if it found facts and the answer was correct.")
    rag.examples.append((_last["question"], _last["sparql"]))
    print(f"✅ Saved as example #{len(rag.examples)}: {_last['question']}")


def show_examples():
    """Print the current few-shot examples (question + SPARQL)."""
    for i, (q, s) in enumerate(_require_graph_rag().examples, 1):
        show(f"**Example {i}:** {q}\n```sparql\n{s.strip()}\n```")


def ask_ontology(question: str, show_steps: bool = True):
    """Graph RAG: question -> SPARQL -> facts from the ontology -> answer."""
    res = _require_graph_rag().answer(question)
    _last.update(res)
    if show_steps:
        tries = len(res["attempts"])
        retry_note = f" (after {tries - 1} automatic fix{'es' if tries > 2 else ''})" if tries > 1 else ""
        show(f"**Question:** {question}\n\n**Step 1 - SPARQL written by the LLM{retry_note}:**\n"
             f"```sparql\n{res['sparql']}\n```\n**Step 2 - Facts found in the ontology:** "
             f"{len(res['facts'])} rows")
        if len(res["facts"]):
            display(res["facts"].head(15))
        show(f"**Step 3 - Answer:** {res['answer']}")
        return None   # already shown; returning it would make Colab print it twice
    return res["answer"]


def ask_without_context(question: str) -> str:
    """Ask the LLM directly, with no retrieved facts (to compare)."""
    return ask_llm(question, system="You are a helpful Ayurveda assistant. Answer briefly.")


def compare(question: str, pdf_db=None):
    """Ask the same question three ways: no RAG, PDF RAG and Graph RAG."""
    rows = [("🤖 LLM alone (no RAG)", ask_without_context(question))]
    if pdf_db is not None:
        rows.append(("📄 PDF RAG", ask_pdf(pdf_db, question, show_steps=False)))
    rows.append(("🕸️ Graph RAG", ask_ontology(question, show_steps=False)))
    cells = "".join(
        f"<tr><td style='vertical-align:top;white-space:nowrap;padding:8px'><b>{m}</b></td>"
        f"<td style='padding:8px'>{html.escape(a).replace(chr(10), '<br>')}</td></tr>"
        for m, a in rows)
    display(HTML(f"<p><b>Question:</b> {html.escape(question)}</p>"
                 f"<table style='border-collapse:collapse;text-align:left'>{cells}</table>"))


# =============================================================================
# Part 4 - Chatbot UI with Gradio
# =============================================================================
def launch_chatbot(title: str = "🌿 Ayurveda Knowledge Assistant",
                   description: str = "Ask questions about medicinal plants. "
                                      "Answers come only from the ontology.",
                   examples: list[str] = None, show_query: bool = True, share: bool = True):
    """Start a chat web app for the Graph RAG system and print a public link."""
    import gradio as gr
    rag = _require_graph_rag()

    def respond(message, history):
        try:
            res = rag.answer(message)
        except FriendlyError as e:
            return f"⚠️ {e}"
        reply = res["answer"]
        if show_query and res["sparql"]:
            reply += ("\n\n<details><summary>🔍 How I searched (SPARQL)</summary>\n\n"
                      f"```sparql\n{res['sparql']}\n```\n</details>")
        return reply

    demo = gr.ChatInterface(fn=respond, title=title, description=description,
                            examples=examples or None)
    demo.launch(share=share)
    # nothing returned: Colab would otherwise print a long technical description of the app
