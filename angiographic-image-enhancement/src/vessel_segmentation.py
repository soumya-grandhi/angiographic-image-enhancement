# Automatic vessel region extraction from enhanced images for structural analysis and visualization
"""
Steps:
1. Adaptive Thresholding
2. Morphological cleanup
"""

import cv2
import numpy as np

def segment_vessels(enhanced_image):

    img = enhanced_image.astype(np.uint8)

    img_blur = cv2.GaussianBlur(img, (5,5), 0)

    _, vessel_mask = cv2.threshold(
        img_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    
    vessel_mask = cv2.morphologyEx(vessel_mask,cv2.MORPH_OPEN, kernel)

    vessel_mask = cv2.morphologyEx(vessel_mask,cv2.MORPH_CLOSE, kernel)

    return vessel_mask
