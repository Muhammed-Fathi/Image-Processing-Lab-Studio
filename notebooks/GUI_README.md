# Local study GUI

This is a separate Streamlit study interface. It reads the five original notebooks and runs only the selected notebook in a fresh Jupyter kernel, from the notebooks directory. It displays each cell's real outputs, including matplotlib figures and text, and a line-by-line Egyptian Arabic explanation for every nonblank source line. The explanation is checked against the exact source before display. No image algorithm is copied into the GUI. Execution errors are shown, not hidden. Outputs remain in browser session memory until cleared; download an executed notebook if you want to save its results. Original notebooks and app.py are unchanged.

From the existing repository root in Windows CMD:

```bat
py -3.11 -m venv .venv-study
.venv-study\Scripts\python.exe -m pip install -r notebooks\gui-requirements.txt
.venv-study\Scripts\python.exe -m ipykernel install --sys-prefix --name image-lab-study
.venv-study\Scripts\python.exe -m streamlit run notebooks\study_gui.py --server.address 127.0.0.1 --server.port 8502
```

If .venv-study already exists, skip its creation. Open http://127.0.0.1:8502 if the browser does not open automatically. Press Ctrl+C in CMD to stop the server. The GUI is local-only; do not expose it to untrusted users because it executes repository notebooks. Each run starts from a fresh kernel. Select a lab, press Run notebook, and expand the line-by-line explanations or choose Explanation only. The existing run_all.py remains available to execute all five notebooks.

Validation: notes match each nonblank source line of the five notebooks at the original study commit. Full GUI and image execution need the local Python environment and repository assets.
