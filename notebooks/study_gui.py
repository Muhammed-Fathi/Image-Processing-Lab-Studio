"""Local study GUI: execute and explain the real notebooks; no copied algorithms."""
import base64
import hashlib
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
import streamlit as st

ROOT = Path(__file__).resolve().parent
LABS = {
    "Lab 1 — RGB & Grayscale": "Lab_01_Image_Fundamentals.ipynb",
    "Lab 2 — Pixel Operations & Color Removal": "Lab_02_Pixel_Operations.ipynb",
    "Lab 3 — Histogram Enhancement": "Lab_03_Histogram_Enhancement.ipynb",
    "Lab 4 — Filtering, SNR & Sharpening": "Lab_04_Filtering_Sharpening.ipynb",
    "Lab 5 — Edge Detection": "Lab_05_Edge_Detection.ipynb",
}
KERNEL = "image-lab-study"

st.set_page_config(page_title="Image Processing Study Studio", page_icon="📘", layout="wide")
st.title("Image Processing — Final Lab Study Studio")
st.caption("5 notebooks · 9 tasks · From scratch · Local execution")
st.sidebar.header("Choose a lab")
label = st.sidebar.radio("Labs", list(LABS))
filename = LABS[label]
path = ROOT / filename
raw = path.read_bytes()
digest = hashlib.sha256(raw).hexdigest()
source = nbformat.reads(raw.decode("utf-8"), as_version=4)
nbformat.validate(source)
notes = json.loads((ROOT / "line_explanations_ar.json").read_text(encoding="utf-8"))
if "runs" not in st.session_state:
    st.session_state.runs = {}
runs = st.session_state.runs
st.sidebar.caption("Run the selected notebook from top to bottom in a fresh Python kernel.")
st.sidebar.caption("The original notebooks and Streamlit project are never overwritten.")
st.header(label)
st.write("اختار اللاب، شغّل الكود، وافتح شرح كل خلية سطر بسطر. النتائج من النوتبوك نفسه، مش صور ثابتة.")
left, right = st.columns(2)
with left:
    run = st.button("Run notebook / تشغيل اللاب", type="primary", use_container_width=True)
with right:
    if st.button("Clear results / مسح النتائج", use_container_width=True):
        runs.pop(filename, None)
if run:
    nb = nbformat.reads(raw.decode("utf-8"), as_version=4)
    error = None
    with st.spinner("Executing notebook cells in a fresh local kernel..."):
        try:
            NotebookClient(
                nb, timeout=300, kernel_name=KERNEL,
                resources={"metadata": {"path": str(ROOT)}},
            ).execute()
        except CellExecutionError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    runs[filename] = {"sha": digest, "nb": nb, "error": error}
run_result = runs.get(filename)
if run_result and run_result["sha"] != digest:
    runs.pop(filename, None)
    run_result = None
if run_result:
    if run_result["error"]:
        st.error("Execution did not complete. Inspect the error below; previous cell outputs may still appear.")
        st.code(run_result["error"], language="text")
    else:
        st.success("All notebook cells executed successfully.")
        st.download_button("Download executed notebook", nbformat.writes(run_result["nb"]),
                           file_name=filename, mime="application/x-ipynb+json")
else:
    st.info("اضغط Run notebook علشان تظهر الصور والنتائج تحت كل خلية.")

view = st.radio("View", ["Code + explanation + output", "Code only", "Explanation only", "Outputs only"],
                horizontal=True)
show_code = view in ("Code + explanation + output", "Code only")
show_notes = view in ("Code + explanation + output", "Explanation only")
show_output = view in ("Code + explanation + output", "Outputs only")

def render_outputs(outputs):
    for out in outputs:
        if out.output_type == "stream":
            st.code(out.get("text", ""), language="text")
        elif out.output_type == "error":
            st.error(f'{out.get("ename", "")}: {out.get("evalue", "")}')
        elif out.output_type in ("display_data", "execute_result"):
            data = out.get("data", {})
            if "image/png" in data:
                st.image(base64.b64decode(data["image/png"]))
            elif "image/jpeg" in data:
                st.image(base64.b64decode(data["image/jpeg"]))
            elif "text/plain" in data:
                st.code(data["text/plain"], language="text")

code_index = 0
for idx, cell in enumerate(source.cells):
    if cell.cell_type == "markdown":
        if view != "Outputs only":
            st.markdown(cell.source)
        continue
    if cell.cell_type != "code":
        continue
    st.subheader(f"Code cell {code_index + 1}")
    if show_code:
        st.code(cell.source, language="python", line_numbers=True)
    if show_notes:
        entries = notes[filename][code_index]
        current = [(i+1, line) for i, line in enumerate(cell.source.splitlines()) if line.strip()]
        stored = [(item["line"], item["source"]) for item in entries]
        if current != stored:
            st.warning("Notebook source changed; these explanations no longer match the code. Update the notes.")
        else:
            with st.expander("شرح كل سطر بالعربي", expanded=view == "Explanation only"):
                for item in entries:
                    st.caption(f'Line {item["line"]}')
                    st.code(item["source"], language="python")
                    st.write(item["explanation"])
    if show_output and run_result:
        executed_cell = run_result["nb"].cells[idx]
        render_outputs(executed_cell.get("outputs", []))
    code_index += 1
    st.divider()
st.sidebar.download_button("Original notebook (.ipynb)", raw, file_name=filename,
                           mime="application/x-ipynb+json")
