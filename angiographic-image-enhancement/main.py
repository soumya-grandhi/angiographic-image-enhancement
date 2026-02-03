from src.preprocessing import preprocess_image
from src.neutrosophic import neutrosophic_transform, enhance_image
from src.feature_extraction import extract_features
from src.evaluation import evaluate_image
from src.dataset_evaluation import evaluate_dataset
import cv2

input_image = "data/raw/5.jpg"
output_image = "data/processed/sample_processed.jpg"

processed = preprocess_image(input_image,output_image)

T,I,F = neutrosophic_transform(processed)
enhanced = enhance_image(T,I,F)

cv2.imwrite("outputs/enhanced_images/sample_enhanced.jpg",enhanced)

features = extract_features(enhanced)

original = cv2.imread(input_image, cv2.IMREAD_GRAYSCALE)
psnr, ssim = evaluate_image(original, enhanced)

dataset_path = "data/raw"
evaluate_dataset(dataset_path)

