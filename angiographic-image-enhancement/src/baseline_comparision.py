import cv2
import numpy as np
import os
import pandas as pd

from src.evaluation import evaluate_image, contrast_improvement_index, edge_preservation_index
from src.neutrosophic import neutrosophic_transform, enhance_image
from src.preprocessing import preprocess_image

def histogram_equalization(image):
    return cv2.equalizeHist(image)

def clahe_enhancement(image):
    clahe = cv2.createCLAHE(clipLimit = 2.0, tileGridSize=(8,8))
    return clahe.apply(image)

def gaussian_filtering(image):
    return cv2.GaussianBlur(image, (5,5), 0)

def neutrosophic_enhancement(image):
    T,I,F = neutrosophic_transform(image)
    enhanced = enhance_image(T,I,F)
    return enhanced

def compute_all_metrics(original, enhanced):
    psnr, ssim = evaluate_image(original, enhanced)
    return {
        "PSNR": round(psnr, 4),
        "SSIM": round(ssim, 4),
        "EPI" : round(edge_preservation_index(original, enhanced), 4),
        "CII" : round(contrast_improvement_index(original, enhanced), 4),
    }

def comparison(dataset_path):
    image_files = [
        f for f in os.listdir(dataset_path)
        if f.lower().endswith(('.jpg','.png','.jpeg'))
    ]
    methods = {
        "Histogram Equalization" : histogram_equalization,
        "CLAHE"                  : clahe_enhancement,
        "Gaussian Filtering"     : gaussian_filtering,
        "Proposed (Neutrosophic)": neutrosophic_enhancement,
    }

    results = {m: {"PSNR": [], "SSIM": [], "EPI": [], "CII": []} for m in methods}

    for fname in image_files:
        fpath = os.path.join(dataset_path,fname)
        original = preprocess_image(fpath)

        if original.dtype != np.uint8:
            original = (original * 255).astype(np.uint8)

        if len(original.shape) == 3:
            original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

        for method_name, method_fn in methods.items():
            try:
                enhanced = method_fn(original)
 
                if enhanced.dtype != np.uint8:
                    enhanced = np.clip(enhanced * 255, 0, 255).astype(np.uint8)
 
                metrics = compute_all_metrics(original, enhanced)
 
                for key in ["PSNR", "SSIM", "EPI", "CII"]:
                    results[method_name][key].append(metrics[key])
 
            except Exception as e:
                print(f"[WARN] {method_name} failed on {fname}: {e}")
                continue

    print(f"{'Method':<28} {'PSNR':>8} {'SSIM':>8} {'EPI':>8} {'CII':>8}")
 
    rows = []
    for method_name, metric_lists in results.items():
        avg_psnr = round(np.mean(metric_lists["PSNR"]), 4)
        avg_ssim = round(np.mean(metric_lists["SSIM"]), 4)
        avg_epi  = round(np.mean(metric_lists["EPI"]),  4)
        avg_cii  = round(np.mean(metric_lists["CII"]),  4)
 
        marker = " ◄ YOUR METHOD" if "Neutrosophic" in method_name else ""
        print(f"{method_name:<28} {avg_psnr:>8} {avg_ssim:>8} {avg_epi:>8} {avg_cii:>8}{marker}")
 
        rows.append({
            "Method": method_name,
            "PSNR"  : avg_psnr,
            "SSIM"  : avg_ssim,
            "EPI"   : avg_epi,
            "CII"   : avg_cii,
        })
 
    df = pd.DataFrame(rows)
    output_csv = "comparison_results.csv"
    df.to_csv(output_csv, index=False)
    print(df.to_string(index=False))
 
    return df