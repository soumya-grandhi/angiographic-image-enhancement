# Angiographic Image Enhancement using Neutrosophic Theory and Deep Learning

This project presents an uncertainty-aware software pipeline for enhancing angiographic
medical images. The system improves vessel visibility by explicitly modeling ambiguity
using Neutrosophic Set Theory and extracting efficient deep features using a lightweight
deep learning model (MobileNetV2).

---

## 🔍 Problem Statement

Angiographic images often suffer from noise, low contrast, overlapping structures, and
ambiguous vessel boundaries, making reliable analysis difficult using traditional image
processing techniques. This project addresses these challenges by introducing an
uncertainty-aware enhancement approach that improves image clarity while avoiding
over-enhancement and artificial vessel amplification.

---

## 🧠 Proposed Approach

The system follows a modular image-processing pipeline:

1. Image acquisition and preprocessing (resizing, normalization, noise reduction)
2. Neutrosophic transformation to model:
   - Truth (T)
   - Indeterminacy (I)
   - Falsity (F)
3. Uncertainty-aware image enhancement
4. Deep feature extraction using MobileNetV2
5. Quantitative and qualitative evaluation

---

## 🏗️ Project Architecture

Input Image
↓
Preprocessing
↓
Neutrosophic Transformation (T, I, F)
↓
Image Enhancement
↓
MobileNetV2 Feature Extraction
↓
Evaluation & Visualization


---

## 📊 Evaluation Metrics

Since the project focuses on image enhancement rather than diagnosis or segmentation,
the following metrics are used:

- **PSNR** – Noise reduction quality
- **SSIM** – Structural similarity analysis
- **Edge Preservation Index (EPI)** – Vessel boundary behavior
- **Contrast Improvement Index (CII)** – Contrast stability
- **Visual comparison** – Qualitative interpretability

---

## 📈 Dataset-Level Results

| Metric | Value |
|------|------|
| Average PSNR | 25.88 |
| Average SSIM | 0.5745 |
| Average EPI | 0.18 |
| Average CII | 1.00 |

> A lower EPI indicates suppression of spurious noise edges rather than loss of
> clinically relevant vessel boundaries.

---

## 📁 Repository Structure

data/ → Dataset placeholders (not included)
src/ → Core implementation modules
notebooks/ → Exploratory visualization and analysis
outputs/ → Generated enhanced images
main.py → Dataset-level execution


---

## 📓 Notebooks

The `notebooks/exploratory_analysis.ipynb` file is used for:
- Visualizing preprocessing and enhancement stages
- Displaying Neutrosophic components (T, I, F)
- Comparing original vs enhanced images
- Supporting qualitative evaluation

The notebook is not required to run the main pipeline.

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

⚠️ Disclaimer

This project is intended for academic and research purposes only. It does not perform
medical diagnosis and is not suitable for clinical deployment.

👨‍💻 Author

Developed as an academic project focusing on uncertainty-aware medical image enhancement.

---