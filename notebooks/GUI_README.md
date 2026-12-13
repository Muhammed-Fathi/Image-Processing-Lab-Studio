# Image Processing Studio — interactive GUI

English-only local interface for all five from-scratch notebooks and nine tasks. Upload an image or select an existing sample, configure the operation, click Apply processing, compare before/after and download PNG results. No code or Arabic explanation is displayed. The old notebook-viewer interface and its explanation file are removed.

The GUI uses the original checked-in notebook function definitions via notebook_engine.py (without running notebook presentation cells). Small adapters use the same inline formulas for channel splitting, arithmetic, noise, kernels and masks. The five notebooks and main Streamlit app are unchanged. Image resizing, when enabled, is input preparation only. The algorithms do not use OpenCV processing functions. Lab 4 and Lab 5 operate on grayscale as in the notebooks. Selective color removal preserves pixels outside the mask exactly on the working image; reconstruction of covered pixels is approximate. When an uploaded image is already noisy, choose Noise = None to filter it without injecting additional noise; no reference SNR is claimed.

Windows CMD, existing repository root:

```bat
if not exist ".venv-study\Scripts\python.exe" py -3.11 -m venv .venv-study
.venv-study\Scripts\python.exe -m pip install -r notebooks\gui-requirements.txt
.venv-study\Scripts\python.exe -m streamlit run notebooks\study_gui.py --server.address 127.0.0.1 --server.port 8502
```

Open http://localhost:8502. Stop with Ctrl+C. No ipykernel registration is required for this GUI. For notebook execution separately, use run_all.py as before.

Testing: run `.venv-study\Scripts\python.exe notebooks\test_gui_engine.py` for synthetic algorithm smoke tests, then exercise the UI with a real upload. The GUI runs locally and should not be exposed to untrusted users.
