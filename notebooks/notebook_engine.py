"""Reuse the teaching notebooks' algorithm definitions, without running display cells.

Only trusted, checked-in notebooks are read as Python source. Uploaded images
are data, never code. The GUI's small adapters reproduce the inline notebook
formulas and expose adjustable parameters.
"""
import ast
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SPECS = {
    1: ("Lab_01_Image_Fundamentals.ipynb", ("to_gray",)),
    2: ("Lab_02_Pixel_Operations.ipynb", ("byte", "fill_mask")),
    3: ("Lab_03_Histogram_Enhancement.ipynb", ("to_gray", "byte", "histogram", "stretch", "equalize", "change_Y")),
    4: ("Lab_04_Filtering_Sharpening.ipynb", ("to_gray", "byte", "filter3", "median3", "snr")),
    5: ("Lab_05_Edge_Detection.ipynb", ("to_gray", "byte", "filter3", "normalize", "thin_edges", "hysteresis")),
    6: ("Lab_06_Image_Restoration_Segmentation.ipynb", ("to_gray", "morphology", "restore_image", "otsu", "count_components", "segment_image")),
}

@lru_cache(maxsize=6)
def notebook_functions(lab):
    name, wanted = SPECS[lab]
    book = json.loads((ROOT / name).read_text(encoding="utf-8"))
    nodes = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted:
                    nodes[node.name] = node
    if set(nodes) != set(wanted):
        raise RuntimeError(f"Missing algorithm definitions in {name}")
    namespace = {"np": np}
    module = ast.Module(body=[nodes[key] for key in wanted], type_ignores=[])
    exec(compile(module, str(ROOT / name), "exec"), namespace)
    return {key: namespace[key] for key in wanted}

TASKS = {
    "RGB Channel Separation": 1, "Custom Grayscale": 1,
    "Arithmetic Operations": 2, "Negative / Solarization": 2,
    "Selective Color Removal": 2, "Histogram Enhancement": 3,
    "Noise Reduction + SNR": 4, "Blur & Sharpening": 4,
    "Edge Detection": 5, "Image Restoration & Segmentation": 6,
}
G = np.array([[1,2,1],[2,4,2],[1,2,1]], dtype=float)/16
L = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]])
KX = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
KY = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])

def apply(task, img, p):
    """Return (reference image, labeled output arrays, metrics, histogram flag)."""
    f = notebook_functions(TASKS[task])
    images, metrics = {}, {}
    reference = img
    histogram_flag = False

    if task == "RGB Channel Separation":
        for i, name in enumerate(("Red", "Green", "Blue")):
            isolated = np.zeros_like(img)
            isolated[:,:,i] = img[:,:,i]
            images[name + " intensity"] = img[:,:,i]
            images[name + " isolated"] = isolated
        y, x = p["y"], p["x"]
        metrics["Selected pixel (R, G, B)"] = str(tuple(int(v) for v in img[y,x]))
    elif task == "Custom Grayscale":
        images["Grayscale"] = f["to_gray"](img)
    elif task == "Arithmetic Operations":
        I = img.astype(float)
        c = p["constant"]
        op = p["operation"]
        if op == "Add":
            out = I + c
        elif op == "Subtract":
            out = I - c
        elif op == "Multiply":
            out = I * c
        elif op == "Divide":
            if c == 0:
                raise ValueError("Division by zero is not allowed.")
            out = I / c
        else:
            raise ValueError("Unknown arithmetic operation.")
        images[op] = f["byte"](out)
        metrics["Mean intensity before"] = round(float(I.mean()), 2)
        metrics["Mean intensity after"] = round(float(images[op].mean()), 2)
    elif task == "Negative / Solarization":
        if p["operation"] in ("Negative", "Both"):
            images["Negative"] = 255-img
        if p["operation"] in ("Solarization", "Both"):
            mask = img >= p["threshold"]
            solar = img.copy()
            solar[mask] = 255-img[mask]
            images["Solarization"] = solar
            metrics["Affected pixels (%)"] = round(float(100*mask.any(axis=2).mean()), 2)
    elif task == "Selective Color Removal":
        R, Gc, B = [img[:,:,i].astype(int) for i in range(3)]
        high, low = p["high"], p["low"]
        color = p["color"]
        if color == "Yellow":
            mask = (R>=high)&(Gc>=high)&(B<=low)
        elif color == "Red":
            mask = (R>=high)&(Gc<=low)&(B<=low)
        elif color == "Green":
            mask = (Gc>=high)&(R<=low)&(B<=low)
        elif color == "Blue":
            mask = (B>=high)&(R<=low)&(Gc<=low)
        elif color == "Cyan":
            mask = (Gc>=high)&(B>=high)&(R<=low)
        else:
            mask = (R>=high)&(B>=high)&(Gc<=low)
        if low >= high:
            raise ValueError("Low channel threshold must be less than high threshold.")
        h, w = mask.shape
        x1, x2 = p["xrange"]
        y1, y2 = p["yrange"]
        roi = np.zeros((h,w), dtype=bool)
        roi[int(h*y1/100):int(np.ceil(h*y2/100)),
            int(w*x1/100):int(np.ceil(w*x2/100))] = True
        mask &= roi
        if mask.all():
            raise ValueError("The mask covers the entire image; select a smaller region.")
        # Reject very large masks to avoid impractically slow iterative filling.
        if mask.mean() > 0.25:
            raise ValueError("Mask covers over 25% of the image. Narrow the region or adjust thresholds.")
        result = f["fill_mask"](img, mask) if mask.any() else img.copy()
        assert np.array_equal(result[~mask], img[~mask])
        images["Selected color mask"] = mask.astype(np.uint8)*255
        images["Color removed"] = result
        metrics["Selected pixels"] = int(mask.sum())
        metrics["Outside mask unchanged"] = "Yes (exact)"
    elif task == "Histogram Enhancement":
        Y = f["to_gray"](img)
        for method in (["Stretching","Equalization"] if p["operation"]=="Both" else [p["operation"]]):
            enhanced = f["stretch"](Y) if method=="Stretching" else f["equalize"](Y)
            result = f["change_Y"](img, Y, enhanced)
            images[method] = f["byte"](result.astype(float)+p["brightness"])
        histogram_flag = True
    elif task == "Noise Reduction + SNR":
        reference = f["to_gray"](img)
        rng = np.random.default_rng(p["seed"])
        if p["noise"] == "Salt & pepper":
            r = rng.random(reference.shape)
            noisy = reference.copy()
            ratio = p["amount"]/100
            noisy[r<ratio/2] = 0
            noisy[r>=1-ratio/2] = 255
        elif p["noise"] == "Gaussian":
            noisy = f["byte"](reference.astype(float)+rng.normal(0,p["sigma"],reference.shape))
        else:
            noisy = reference.copy()
        images["Noisy input" if p["noise"]!="None" else "Filter input"] = noisy
        methods = ["Mean","Gaussian","Median"] if p["filter"]=="Compare all" else [p["filter"]]
        for method in methods:
            if method=="Median":
                out = f["median3"](noisy)
            else:
                kernel = G if method=="Gaussian" else np.ones((3,3))/9
                out = f["byte"](f["filter3"](noisy,kernel))
            images[method+" filtered"] = out
        if p["noise"]!="None":
            for label, output in images.items():
                metrics[label+" SNR (dB)"] = round(float(f["snr"](reference,output)),2)
    elif task == "Blur & Sharpening":
        reference = f["to_gray"](img)
        blurred = reference.astype(float)
        for _ in range(p["passes"]):
            blurred = f["filter3"](blurred,G)
        blurred = f["byte"](blurred)
        images["Gaussian blur"] = blurred
        base = blurred.astype(float)
        strength = p["strength"]
        method = p["operation"]
        if method in ("Laplacian","Compare all"):
            images["Laplacian sharpened"] = f["byte"](base+strength*f["filter3"](blurred,L))
        if method in ("Custom kernel","Compare all"):
            kernel = strength*L.astype(float)
            kernel[1,1] += 1
            images["Custom kernel sharpened"] = f["byte"](f["filter3"](blurred,kernel))
        if method in ("Unsharp masking","Compare all"):
            images["Unsharp masking"] = f["byte"](base+strength*(base-f["filter3"](blurred,G)))
    elif task == "Edge Detection":
        reference = f["to_gray"](img)
        filter3, norm = f["filter3"], f["normalize"]
        method = p["operation"]
        if method in ("Sobel","Compare all"):
            gx, gy = filter3(reference,KX), filter3(reference,KY)
            images["Sobel X"] = norm(abs(gx))
            images["Sobel Y"] = norm(abs(gy))
            images["Sobel magnitude"] = norm((gx**2+gy**2)**0.5)
        if method in ("Laplacian","Compare all"):
            images["Laplacian"] = norm(abs(filter3(reference,-L)))
        if method in ("Canny","Compare all"):
            smooth = filter3(reference,G)
            gx, gy = filter3(smooth,KX), filter3(smooth,KY)
            mag = (gx**2+gy**2)**0.5
            angle = (np.arctan2(gy,gx)*180/np.pi)%180
            thin = f["thin_edges"](mag,angle)
            if p["intermediate"]:
                images["Canny smoothing"] = f["byte"](smooth)
                images["Canny gradient"] = norm(mag)
                images["Canny NMS"] = norm(thin)
            images["Canny"] = f["hysteresis"](thin,p["low"],p["high"])
    elif task == "Image Restoration & Segmentation":
        reference = f["to_gray"](img)
        dark = p.get("dark", False)
        working = 255-reference if dark else reference
        opened, restored = f["restore_image"](working,p["opening"],p["closing"])
        if dark:
            opened, restored = 255-opened, 255-restored
        mask, objects, threshold, count = f["segment_image"](restored,p.get("threshold"),dark)
        if p.get("intermediate", False):
            images["Opening"] = opened
        images["Restored image"] = restored
        images["Segmentation mask"] = mask
        images["Extracted objects"] = objects
        metrics["Threshold"] = int(threshold)
        metrics["Foreground components (8-connected)"] = count
    return reference, images, metrics, histogram_flag
