# Final lab — From scratch study notebooks

Six independent notebooks, ten project tasks. The original Streamlit implementation is untouched. No cv2 processing functions or src imports: only cv2.imread for image input; NumPy arithmetic, slicing, array allocation, random number generation, padding, numeric sorting/reductions and elementary math are allowed; Matplotlib is for display. All image algorithms are explicit.

Run each from this folder or repository root. Original images are already in assets/samples; Task 5 deliberately overlays a synthetic yellow line on the existing poppies photo, then estimates the hidden pixels. No global channel deletion. Labs 4/5 use grayscale to simplify coding; the previous Streamlit color implementation is unchanged. Canny has all five stages, using 4-direction quantization for NMS. No promise of pixel-exact OpenCV output.

Windows CMD, repository root:

```bat
py -3.11 -m venv .venv-study
.venv-study\Scripts\python.exe -m pip install -r notebooks\requirements.txt
.venv-study\Scripts\python.exe notebooks\run_all.py
.venv-study\Scripts\python.exe -m notebook notebooks
```

Or open each notebook in VS Code and select the .venv-study interpreter. Run All. The test runner executes the notebooks on the actual repository assets and writes executed copies to the system temp directory (not tracked). Images are displayed when opening those copies. It exits nonzero on any failed cell.

Source photographs and license notes: ../docs/FINAL_LAB_ASSET_PLAN.md. Rock derivative remains CC BY-SA 4.0. All outputs are generated from the checked-in assets when run.

Study order: 01 (channels, gray), 02 (arithmetic, negative/solarization, corrected color removal), 03 (histogram), 04 (noise/filtering/SNR/sharpening), 05 (edges), 06 (morphological restoration and Otsu segmentation). Each includes explanations in Egyptian Arabic, English terms and assertions. 

Lab 6 uses the uploaded assignment's degraded image and reference mask, losslessly re-encoded as PNG. The reference mask is used only in evaluation. Default opening 3×3 and closing 7×7; Otsu threshold and component count are implemented manually.
