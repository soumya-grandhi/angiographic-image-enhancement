"""
This is the 2nd step and the core in the pipeline.

We will convert the grayscale angiographic image into three components:
1. Truth: how likely a pixel belongs to a vessel
2. Indeterminacy: how uncertain / noisy the pixel is
3. Falsity: how unlikely the pixel belongs to a vessel

This is because we want to show and repair uncertainty instead of covering them.

Logic:
1. Normalize image to [0,1]
2. Compute:
    a. T -> normalized intensity
    b. F -> inverse of intensity
    c. I -> local uncertainty using deviation from mean (similar to standard deviation)
3. Combine components to enhance vessels
"""

import cv2
import numpy as np

def neutrosophic_transform(image):
    img = image.astype(np.float32)/255.0

    T = img
    F = 1.0 - img
    mean = cv2.GaussianBlur(img, (5,5),0)
    I = np.abs(img-mean)

    I = I/(np.max(I)+1e-8)

    return T,I,F

def enhance_image(T,I,F):
    enhanced = T - 0.3 * I
    enhanced = np.clip(enhanced, 0, 1)
    enhanced = (enhanced*255).astype(np.uint8)
    return enhanced
