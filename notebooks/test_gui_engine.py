"""Synthetic smoke checks for all ten GUI operations; no Streamlit needed."""
import numpy as np
from notebook_engine import apply

img = np.zeros((20,30,3),dtype=np.uint8)
img[:,:15] = [200,40,30]
img[:,15:] = [10,120,220]
tests = [
    ("RGB Channel Separation",{"x":0,"y":0}),
    ("Custom Grayscale",{}),
    ("Arithmetic Operations",{"operation":"Add","constant":50}),
    ("Negative / Solarization",{"operation":"Both","threshold":170}),
    ("Selective Color Removal",{"color":"Yellow","high":180,"low":100,"xrange":(0,100),"yrange":(0,100)}),
    ("Histogram Enhancement",{"operation":"Both","brightness":0}),
    ("Noise Reduction + SNR",{"noise":"Salt & pepper","filter":"Compare all","seed":42,"amount":8,"sigma":20}),
    ("Blur & Sharpening",{"passes":2,"operation":"Compare all","strength":1.0}),
    ("Edge Detection",{"operation":"Compare all","low":50,"high":150,"intermediate":True}),
    ("Image Restoration & Segmentation",{"opening":3,"closing":7,"threshold":None,"dark":False,"intermediate":True}),
]
damaged = img.copy()
damaged[5:7,3:10] = [255,255,0]
for task,p in tests:
    source = damaged if task=="Selective Color Removal" else img
    ref, outputs, metrics, hist = apply(task,source,p)
    assert outputs
    for name,out in outputs.items():
        assert out.shape[:2]==source.shape[:2], (task,name)
        assert out.dtype==np.uint8, (task,name,out.dtype)
    if task=="Selective Color Removal":
        assert np.array_equal(outputs["Color removed"],img)
        assert metrics["Outside mask unchanged"]=="Yes (exact)"
    if task=="Custom Grayscale":
        assert outputs["Grayscale"][0,0]==86
    if task=="Arithmetic Operations":
        assert outputs["Add"][0,0].tolist()==[250,90,80]
    print("PASS:",task)
from pathlib import Path
from PIL import Image
assets = Path(__file__).resolve().parent.parent / "assets"
with Image.open(assets / "samples" / "restoration_degraded.png") as im:
    degraded = np.array(im.convert("RGB"))
with Image.open(assets / "restoration_reference_mask.png") as im:
    expected = np.array(im.convert("L")) > 0
params = {"opening":3,"closing":7,"threshold":None,"dark":False,"intermediate":True}
_, results, metrics, _ = apply("Image Restoration & Segmentation", degraded, params)
actual = results["Segmentation mask"] > 0
iou = (actual & expected).sum() / (actual | expected).sum()
assert metrics["Threshold"] == 64
assert metrics["Foreground components (8-connected)"] == 3
assert iou > 0.99
assert (results["Extracted objects"][~actual] == 0).all()
print(f"PASS: provided restoration sample (IoU={100*iou:.4f}%)")
print("10/10 operations passed.")
