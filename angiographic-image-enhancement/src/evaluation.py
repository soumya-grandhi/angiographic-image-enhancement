"""
Evaluation Metrics: 
Compare original and enhanced image using performance metrics such as
PSNR -> measures noise reduction
SSIM -> measures structural similarity (for medical images)
"""

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def evaluate_image(original, enhanced):
    if original.shape != enhanced.shape:
        enhanced = cv2.resize(enhanced, (original.shape[1], original.shape[0]))

    psnr_value = peak_signal_noise_ratio(original,enhanced, data_range = 255)
    ssim_value = structural_similarity(original, enhanced, data_range=255)

    return psnr_value, ssim_value