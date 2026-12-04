"""Execute a notebook end to end with a fake LLM (no API key needed).

Skips the Hugging Face download cell, runs Gradio without a public link.
Run:  .venv/bin/python build/test_notebook.py WS3_Tutorial.ipynb
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1] if len(sys.argv) > 1 else "WS3_Tutorial.ipynb"
nb = nbformat.read(ROOT / name, as_version=4)

FAKE = '''
import siker_helpers as _sh
from build.examples import EXAMPLES as _EX
def _fake(prompt, system=None, temperature=0.3):
    if system == _sh.SPARQL_SYSTEM:
        return _EX[0][1]
    return "FAKE ANSWER (" + prompt[:40].replace("\\n", " ") + "...)"
_sh.ask_llm = _fake
ask_llm = _fake
setup_llm = lambda *a, **k: print("fake LLM")
'''

cells = []
for c in nb.cells:
    if c.cell_type == "code":
        if "load_small_model" in c.source:
            continue
        c.source = c.source.replace("share=True", "share=False")
        c.source = c.source.replace("launch_chatbot(", "launch_chatbot(share=False, ")
    cells.append(c)
    if c.cell_type == "code" and "from siker_helpers import" in c.source:
        cells.append(nbformat.v4.new_code_cell(FAKE))
cells.append(nbformat.v4.new_code_cell("import gradio as gr; gr.close_all(); print('NOTEBOOK OK')"))
nb.cells = cells

NotebookClient(nb, timeout=600, kernel_name="python3",
               resources={"metadata": {"path": str(ROOT)}}).execute()
for c in nb.cells:
    if c.cell_type == "code":
        for o in c.get("outputs", []):
            if o.output_type == "error":
                print("ERROR in cell:\n", c.source[:200], "\n", o.ename, o.evalue)
                sys.exit(1)
last = nb.cells[-1].outputs[0].get("text", "")
print(name, "->", last.strip())
