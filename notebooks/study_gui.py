"""English-only interactive image processing GUI (local Streamlit app)."""
import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from notebook_engine import apply, notebook_functions

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / "assets" / "samples"
LABS = {
    "Lab 1 · Image Fundamentals": ["RGB Channel Separation", "Custom Grayscale"],
    "Lab 2 · Pixel Operations": ["Arithmetic Operations", "Negative / Solarization", "Selective Color Removal"],
    "Lab 3 · Histogram Enhancement": ["Histogram Enhancement"],
    "Lab 4 · Filtering & Sharpening": ["Noise Reduction + SNR", "Blur & Sharpening"],
    "Lab 5 · Edge Detection": ["Edge Detection"],
    "Lab 6 · Restoration & Segmentation": ["Image Restoration & Segmentation"],
}
SAMPLES = {
    "RGB Channel Separation": "poppies_rgb_grayscale.jpg",
    "Custom Grayscale": "poppies_rgb_grayscale.jpg",
    "Arithmetic Operations": "dark_floral_tones.jpg",
    "Negative / Solarization": "sunset_solarization.jpg",
    "Selective Color Removal": "poppies_rgb_grayscale.jpg",
    "Histogram Enhancement": "rock_low_contrast.png",
    "Noise Reduction + SNR": "museum_clean.jpg",
    "Blur & Sharpening": "museum_clean.jpg",
    "Edge Detection": "blue_cast_compass.jpg",
    "Image Restoration & Segmentation": "restoration_degraded.png",
}
st.set_page_config(page_title="Image Processing Studio", page_icon="🖼️", layout="wide")
st.title("Image Processing Studio")
st.caption("From-scratch algorithms · 6 labs · 10 tasks")
st.sidebar.header("Workspace")
lab = st.sidebar.radio("Lab", list(LABS))
task = st.sidebar.selectbox("Task", LABS[lab], key="task_"+lab)
st.sidebar.divider()
source = st.sidebar.radio("Image source", ["Upload image","Sample image"])
if source == "Upload image":
    upload = st.sidebar.file_uploader("Choose an image", type=["png","jpg","jpeg","bmp","webp","tif","tiff"])
    if upload is None:
        st.header(task)
        st.info("Upload an image from the sidebar, or select Sample image to try a built-in example.")
        st.stop()
    data = upload.getvalue()
else:
    samples = sorted(p.name for p in ASSETS.iterdir() if p.suffix.lower() in (".png",".jpg",".jpeg"))
    preferred = SAMPLES[task]
    chosen = st.sidebar.selectbox("Sample", samples, index=samples.index(preferred) if preferred in samples else 0,
                                    key="sample_"+task)
    data = (ASSETS / chosen).read_bytes()
try:
    with Image.open(io.BytesIO(data)) as opened:
        if opened.width*opened.height > 40_000_000:
            raise ValueError("Image exceeds 40 megapixels. Please resize before uploading.")
        image = ImageOps.exif_transpose(opened).convert("RGB")
except Exception as exc:
    st.error(f"Could not read image: {exc}")
    st.stop()
size = image.size
limit = st.sidebar.checkbox("Limit processing size to 1000 px (faster)", value=True)
if limit and max(image.size)>1000:
    image.thumbnail((1000,1000), Image.Resampling.LANCZOS)
if not limit and image.width*image.height>4_000_000:
    st.error("Full-size processing is limited to 4 megapixels. Enable the size limit or upload a smaller image.")
    st.stop()
img = np.array(image)
h,w = img.shape[:2]
st.sidebar.caption(f"Source: {size[0]} × {size[1]} · Working: {w} × {h}")
st.header(task)
st.caption("All results are computed from the current image. No pre-rendered filter outputs.")
if size != image.size:
    st.info("The working image was resized for performance. Disable the size limit to preserve original pixels when supported.")

# The only synthetic example is clearly labeled, and is optional.
demo_line = False
if task=="Selective Color Removal" and source=="Sample image":
    demo_line = st.checkbox("Add a demo yellow line to the sample", value=True)
    if demo_line:
        img = img.copy()
        img[max(0,h//2-2):min(h,h//2+3),w//4:max(w//4+1,3*w//4)] = [255,255,0]
p = {}
with st.container(border=True):
    st.subheader("Settings")
    a,b,c = st.columns(3)
    if task=="RGB Channel Separation":
        p["x"] = a.number_input("Pixel X", 0, w-1, 0) if w>1 else 0
        p["y"] = b.number_input("Pixel Y", 0, h-1, 0) if h>1 else 0
        c.caption("Intensity maps and isolated RGB channels.")
    elif task=="Custom Grayscale":
        st.caption("Weighted RGB luminance: 0.299R + 0.587G + 0.114B.")
    elif task=="Arithmetic Operations":
        p["operation"] = a.selectbox("Operation", ["Add","Subtract","Multiply","Divide"])
        if p["operation"] in ("Add","Subtract"):
            p["constant"] = b.slider("Constant", 0,255,50)
        else:
            p["constant"] = b.slider("Factor",0.1,5.0,1.8 if p["operation"]=="Multiply" else 2.0,0.1)
    elif task=="Negative / Solarization":
        p["operation"] = a.selectbox("Operation",["Negative","Solarization","Both"],index=2)
        p["threshold"] = b.slider("Solarization threshold",0,255,170)
    elif task=="Selective Color Removal":
        p["color"] = a.selectbox("Target color",["Yellow","Red","Green","Blue","Cyan","Magenta"])
        p["high"] = b.slider("High channel threshold",0,255,180)
        p["low"] = c.slider("Low channel threshold",0,255,100)
        demo_x = (int(100*(w//4)/w), min(100, int(np.ceil(100*max(w//4+1,3*w//4)/w))))
        demo_y = (int(100*max(0,h//2-2)/h), min(100,int(np.ceil(100*min(h,h//2+3)/h))))
        p["xrange"] = st.slider("Horizontal region (%)",0,100,demo_x if demo_line else (0,100),key="roi_x_"+str(demo_line))
        p["yrange"] = st.slider("Vertical region (%)",0,100,demo_y if demo_line else (0,100),key="roi_y_"+str(demo_line))
        st.caption("Only matching pixels inside this region are filled from their neighbors. The original hidden detail cannot be recovered exactly.")
    elif task=="Histogram Enhancement":
        p["operation"] = a.selectbox("Method",["Stretching","Equalization","Both"],index=2)
        p["brightness"] = b.slider("Brightness adjustment",-100,100,0)
    elif task=="Noise Reduction + SNR":
        p["noise"] = a.selectbox("Noise",["Salt & pepper","Gaussian","None"])
        p["filter"] = b.selectbox("Filter",["Compare all","Mean","Gaussian","Median"])
        p["seed"] = int(c.number_input("Random seed",0,1000000,42))
        p["amount"] = a.slider("Salt & pepper (%)",0,40,8)
        p["sigma"] = b.slider("Gaussian sigma",0,80,20)
        st.caption("Filters operate on grayscale. SNR is available when noise is generated from the clean reference; an already-noisy upload has no known clean ground truth.")
    elif task=="Blur & Sharpening":
        p["passes"] = a.slider("Gaussian blur passes (3×3)",1,4,3)
        p["operation"] = b.selectbox("Sharpening",["Compare all","Laplacian","Custom kernel","Unsharp masking"])
        p["strength"] = c.slider("Strength",0.0,3.0,1.0,0.1)
        st.caption("Grayscale processing. Sharpening cannot fully recover lost image detail.")
    elif task=="Edge Detection":
        p["operation"] = a.selectbox("Detector",["Compare all","Sobel","Laplacian","Canny"])
        p["low"] = b.slider("Canny low threshold",1,500,50)
        p["high"] = c.slider("Canny high threshold",2,1000,150)
        p["intermediate"] = st.checkbox("Show intermediate Canny stages")
    elif task=="Image Restoration & Segmentation":
        p["opening"] = a.select_slider("Opening kernel size", options=[1,3,5,7,9,11],value=3)
        p["closing"] = b.select_slider("Closing kernel size", options=[1,3,5,7,9,11,13,15],value=7)
        method = c.selectbox("Segmentation method",["Otsu (automatic)","Manual threshold"])
        p["threshold"] = st.slider("Manual threshold",0,255,127) if method=="Manual threshold" else None
        p["dark"] = st.selectbox("Foreground polarity",["Bright objects","Dark objects"])=="Dark objects"
        p["intermediate"] = st.checkbox("Show opening stage",value=True)
        st.caption("Opening removes foreground specks; closing fills small holes. Kernel size 1 skips that operation. Segmentation uses the restored grayscale image. Results depend on the image and selected settings.")
    run = st.button("Apply processing", type="primary", use_container_width=True)

# Keep results only for the exact image, task and parameter values.
signature = (task,hashlib.sha256(img.tobytes()).hexdigest(),img.shape,repr(p))
if run:
    st.session_state.pop("processing_result",None)
    try:
        with st.spinner("Processing image..."):
            result = apply(task,img,p)
        st.session_state.processing_result = (signature,result)
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
entry = st.session_state.get("processing_result")
st.subheader("Before & After")
if not entry or entry[0]!=signature:
    st.image(img,caption="Original",width=min(700,w))
    st.info("Apply processing to see the result.")
    st.stop()
reference, outputs, metrics, hist = entry[1]
if reference.ndim==2:
    original_col, gray_col = st.columns(2)
    original_col.image(img,caption="Original RGB",use_container_width=True)
    gray_col.image(reference,caption="Working grayscale reference",use_container_width=True)
def png_bytes(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf,format="PNG")
    return buf.getvalue()
for label,output in outputs.items():
    with st.container(border=True):
        left,right = st.columns(2)
        before = reference
        before_label = "Before"
        if task=="Noise Reduction + SNR" and label.endswith(" filtered"):
            before = outputs.get("Noisy input", outputs.get("Filter input"))
            before_label = "Filter input"
        elif task=="Blur & Sharpening" and label!="Gaussian blur":
            before = outputs["Gaussian blur"]
            before_label = "Blurred input"
        elif task=="Image Restoration & Segmentation" and label in ("Segmentation mask","Extracted objects"):
            before = outputs["Restored image"]
            before_label = "Restored input"
        left.image(before,caption=before_label,use_container_width=True)
        right.image(output,caption=label,use_container_width=True)
        right.download_button("Download "+label,png_bytes(output),
                              file_name=label.lower().replace(" ","_")+".png",mime="image/png",key="download_"+label)
if metrics:
    st.subheader("Measurements")
    st.table([{"Measurement": k,"Value": str(v)} for k,v in metrics.items()])
if hist:
    st.subheader("Intensity histograms")
    functions = notebook_functions(3)
    fig, axes = plt.subplots(1,1+len(outputs),figsize=(4*(1+len(outputs)),3),squeeze=False)
    for ax,(name,array) in zip(axes[0],[("Original",img),*outputs.items()]):
        Y = functions["to_gray"](array)
        ax.bar(range(256),functions["histogram"](Y),width=1,color="#64748b")
        ax.set(title=name,xlabel="Intensity",ylabel="Pixel count",xlim=(0,255))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
