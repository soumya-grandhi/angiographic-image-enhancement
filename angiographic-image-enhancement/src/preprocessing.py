"""This is the first step in the pipeline.
This module will:
1. Load an Image
2. Resize it
3. Normalize it
4. Reduce noise
5. Save the output

Takes the raw angiographic image as input and gives a standardized image ready for analysis/
"""

import cv2
import numpy as np
import os
#from src.utils import load_grayscale_image

def preprocess_image(image_path, output_path, img_size=(224,224)):
    #image = load_grayscale_image(image_path)
    
    image = cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Image not found or unable to load")
    
    image = cv2.resize(image,img_size)
    image = image.astype(np.float32)/255.0
    image = cv2.GaussianBlur(image,(5,5),0)
    processed_image = (image*255).astype(np.uint8)
    os.makedirs(os.path.dirname(output_path),exist_ok=True)
    cv2.imwrite(output_path,processed_image)

    return processed_image