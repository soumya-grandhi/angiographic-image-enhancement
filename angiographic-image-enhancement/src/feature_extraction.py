"""
Feature Extraction using MobileNetV2:
MobileNetV2 is a 53-layer CNN architecture, for resource-constrained devices (mobile phones)

-> to extract features efficiently
Steps:
1. pass the enhanced angiographic image and pass it to MobileNetV2
2. extract a compact feature vector
"""

import numpy as np
import cv2
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model

base_model = MobileNetV2(
    weights = "imagenet",
    include_top = False,
    input_shape = (224, 224, 3)
)

model = Model(inputs = base_model.input, outputs = base_model.output)

def extract_features(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    image_rgb = cv2.resize(image_rgb,(224,224)) #MobileNet input size
    
    image_array = np.expand_dims(image_rgb,axis=0)
    image_array = preprocess_input(image_array)

    features = model.predict(image_array)
    features = features.flatten()

    return features