import os
import cv2

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def load_grayscale_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to load image: {path}")
    return image

def save_image(path, image):
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path,image)