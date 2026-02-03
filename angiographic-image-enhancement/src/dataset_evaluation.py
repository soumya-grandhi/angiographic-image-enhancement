import os
import cv2
import numpy as np

from src.preprocessing import preprocess_image
from src.neutrosophic import neutrosophic_transform, enhance_image
from src.evaluation import evaluate_image
from src.advanced_evaluation import edge_preservation_index, contrast_improvement_index

def evaluate_dataset(input_dir):
    psnr_scores = []
    ssim_scores = []
    epi_scores = []
    cii_scores = []

    image_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.jpg','.png','.jpeg'))
    ]

    for image_name in image_files:
        image_path = os.path.join(input_dir, image_name)

        original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if original is None:
            continue

        processed = preprocess_image(
            image_path, output_path=f"data/processed/{image_name}"
        )

        T,I,F = neutrosophic_transform(processed)
        enhanced = enhance_image(T,I,F)

        psnr, ssim = evaluate_image(original, enhanced)

        epi = edge_preservation_index(original, enhanced)
        cii = contrast_improvement_index(original, enhanced)

        psnr_scores.append(psnr)
        ssim_scores.append(ssim)
        epi_scores.append(epi)
        cii_scores.append(cii)

    mean_psnr = np.mean(psnr_scores)
    mean_ssim = np.mean(ssim_scores)
    mean_epi = np.mean(epi_scores)
    mean_cii = np.mean(cii_scores)

    print("Dataset Results:")
    print(f"Average PSNR: {mean_psnr:.2f}")
    print(f"Average SSIM: {mean_ssim:.4f}")
    print(f"Average EPI: {mean_epi:.2f}")
    print(f"Average CII: {mean_cii:.2f}")

    return mean_psnr, mean_ssim