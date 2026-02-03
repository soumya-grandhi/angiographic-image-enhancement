"""
We here add other metrics such as Edge Preservation and Contrast Improvement Index (CII).

1. Edge Preservation: 
-> angiographic images are vessel-centric and vessels means edges
- detect edges using Canny
- compare edge strength before and after
-> should increase or stay same

2. Contrast Improvement Index (CII):
-> angiography suffers from low contrast
-> checks how much contrast improved after enhancement
- CII = C(enh) - C(ori)
- C = (I(max) - I(min)) / (I(max) + I(min))
-> CII must be > 1
"""

import cv2
import numpy as np

def edge_preservation_index(original, enhanced):
    edges_ori = cv2.Canny(original, 50, 150)
    edges_enh = cv2.Canny(enhanced, 50, 150)

    strength_ori = np.sum(edges_ori)
    strength_enh = np.sum(edges_enh)

    if strength_ori == 0:
        return 0
    
    epi = strength_enh/strength_ori
    return epi

def contrast_improvement_index(original, enhanced):
    original = original.astype(np.float32)
    enhanced = enhanced.astype(np.float32)
    
    c_ori = np.std(original)
    c_enh = np.std(enhanced)

    if c_ori == 0: 
        return 0

    cii = c_enh/c_ori
    return cii
