from src.preprocessing import preprocess_image
from src.neutrosophic import neutrosophic_transform, enhance_image
from src.feature_extraction import extract_features
from src.evaluation import evaluate_image
from src.dataset_evaluation import evaluate_dataset
from src.vessel_segmentation import segment_vessels
import cv2

input_image = "data/raw/95.jpg"
output_image = "data/processed/sample_processed.jpg"

processed = preprocess_image(input_image,output_image)

T,I,F = neutrosophic_transform(processed)
enhanced = enhance_image(T,I,F)

cv2.imwrite("outputs/enhanced_images/sample_enhanced.jpg",enhanced)

features = extract_features(enhanced)

original = cv2.imread(input_image, cv2.IMREAD_GRAYSCALE)
psnr, ssim = evaluate_image(original, enhanced)

#print(psnr, ssim)

dataset_path = "data/raw"
evaluate_dataset(dataset_path)

vessel_mask = segment_vessels(enhanced)
cv2.imwrite("outputs/vessel_masks/sample_vessel_mask.png", vessel_mask)
