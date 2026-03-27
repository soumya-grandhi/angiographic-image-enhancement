from src.preprocessing import preprocess_image
from src.neutrosophic import neutrosophic_transform, enhance_image
from src.feature_extraction import extract_features
from src.evaluation import evaluate_image
from src.dataset_evaluation import evaluate_dataset
from src.vessel_segmentation import segment_vessels
from src.baseline_comparison import comparison
import cv2

input_image = "data/raw/95.jpg"

processed = preprocess_image(input_image)

T, I, F = neutrosophic_transform(processed)
enhanced = enhance_image(T, I, F)

cv2.imwrite("outputs/enhanced_images/sample_enhanced.jpg", enhanced)

features = extract_features(enhanced)
print(f"Extracted feature vector shape: {features.shape}")

original = cv2.imread(input_image, cv2.IMREAD_GRAYSCALE)

dataset_path = "data/raw"
evaluate_dataset(dataset_path)

vessel_mask = segment_vessels(enhanced)
cv2.imwrite("outputs/vessel_masks/sample_vessel_mask.png", vessel_mask)

comparison(dataset_path)