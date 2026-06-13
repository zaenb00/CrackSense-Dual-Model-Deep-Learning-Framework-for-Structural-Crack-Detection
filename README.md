# CrackSense — Structural Surface Crack Detection

A dual-model deep learning pipeline for automated crack detection across concrete pavements, bridge decks, and walls. Built on the SDNET2018 dataset (~55,000 labeled images) and deployed as an interactive Streamlit web application.

---

## Overview

CrackSense trains and compares two architectures for binary crack classification (Cracked / Non-Cracked):

- **DualAttentionConvNeXtV2** — a ConvNeXt V2-Base backbone augmented with axial Block and Grid self-attention injected at Stages 2 and 3, enabling spatial and channel-wise focus on crack regions without the cost of full transformer attention.
- **YOLOv8n-cls** — an ultralytics nano classification head optimized for edge deployment with low latency and minimal parameter count.

Both models are served through a Streamlit app that supports single-image inference, Grad-CAM heatmap visualization, ensemble prediction, and a full evaluation dashboard.

---

## Results

| Model | Accuracy | F1 Score | AUC |
|---|---|---|---|
| DualAttentionConvNeXtV2 | 96.8% | 0.968 | 0.993 |
| YOLOv8n-cls | 93.7% | 0.937 | 0.977 |

Evaluation targets (course rubric): Precision > 0.80, Recall > 0.75, F1 > 0.77, AUC > 0.70, Inference FPS > 15.

---

## Dataset

[SDNET2018 — Structural Defects Network](https://www.kaggle.com/datasets/aniruddhsharma/structural-defects-network-concrete-crack-images) (Kaggle)

| Surface | Cracked | Non-Cracked |
|---|---|---|
| Pavements | 2,608 | 21,726 |
| Bridge Decks | 2,025 | 11,595 |
| Walls | 3,851 | 14,287 |
| **Total** | **8,484** | **47,608** |

Split: 80% train / 10% val / 10% test.

---

## Model Architecture

### DualAttentionConvNeXtV2

```
Input 256×256×3
  └─ Stem Conv 4×4 s=4         → 128×128×128
  └─ Stage 1: 3× ConvNeXtV2    → 64×64×128
  └─ Stage 2: 3× ConvNeXtV2    → 32×32×256
       ⊕ Block Attention (spatial gating)
       ⊕ Grid Attention  (channel gating)
  └─ Stage 3: 9× ConvNeXtV2    → 16×16×512
       ⊕ Block Attention
       ⊕ Grid Attention
  └─ Stage 4: 3× ConvNeXtV2    → 8×8×1024
  └─ Global Avg Pool → Dropout → FC(1024→2) → Softmax
```

Loss: Focal Loss + Label Smoothed Cross-Entropy  
Optimizer: AdamW + Cosine LR decay  
Epochs: 50 | Batch: 32 | Early stopping (patience=10)

### YOLOv8n-cls

CSP DarkNet (nano) backbone with a classification head (Global Avg Pool → Dropout → FC → Softmax).  
Loss: Cross-Entropy | Optimizer: SGD + Cosine LR  
Epochs: 50 | Batch: 32 | Pretrained: ImageNet

---

## Augmentation Pipeline (Albumentations)

- RandomHorizontalFlip
- RandomRotate90
- ColorJitter
- GaussianBlur
- GridDistortion
- Normalize (ImageNet mean/std)
- Resize 256×256

---

## Repository Structure

```
cracksense/
├── notebook/
│   └── CrackSense_Notebook.ipynb     # Full training pipeline (Kaggle)
├── app/
│   └── app.py                        # Streamlit inference app
├── models/
│   ├── dualattn_convnextv2_best.pt   # Best DualAttentionConvNeXtV2 weights
│   └── yolov8n_cls_best.pt           # Best YOLOv8n-cls weights
├── charts/
│   ├── dualattn_convnextv2_(all_phases)_curves.png
│   ├── dualattn_convnextv2_confusion_matrix.png
│   ├── yolov8n_confusion_matrix.png
│   ├── augmentation_preview.png
│   └── model_comparison_table.png
├── assets/
│   ├── methodology_diagram.drawio    # Architecture diagram (draw.io)
│   └── poster.pdf                    # Open house evaluation poster
├── data.yaml                         # Dataset config
└── README.md
```

---

## Setup & Usage

### Requirements

```bash
pip install ultralytics albumentations opencv-python-headless Pillow \
            matplotlib seaborn scikit-learn pandas numpy tqdm timm \
            torch torchvision streamlit
```

### Run the Streamlit App

```bash
streamlit run app/app.py
```

The app will open at `http://localhost:8501`. Upload a crack image, select a model (DualAttentionConvNeXtV2, YOLOv8n-cls, or Ensemble), and view the prediction with Grad-CAM overlay.

### Run Inference Programmatically

```python
import torch
from PIL import Image
from torchvision import transforms

model = torch.load("models/dualattn_convnextv2_best.pt")
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

img = Image.open("path/to/image.jpg").convert("RGB")
tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    output = model(tensor)
    pred = torch.softmax(output, dim=1)
    label = "Cracked" if pred[0][1] > 0.5 else "Non-Cracked"
    print(f"{label} ({pred[0][1]:.2%} confidence)")
```

### Training from Scratch

Open `notebook/CrackSense_Notebook.ipynb` on Kaggle with the SDNET2018 dataset attached. The notebook is structured in phases:

- Phase 1 — Dataset exploration and directory mapping
- Phase 2 — Preprocessing and augmentation pipeline
- Phase 3 — DualAttentionConvNeXtV2 architecture definition
- Phase 4 — YOLOv8n-cls training
- Phase 5 — Evaluation: confusion matrices, ROC curves, comparison table
- Phase 6 — Grad-CAM visualization
- Phase 7 — Streamlit app deployment via ngrok

---

## Streamlit App Features

- Single-image inference with confidence score
- Grad-CAM heatmap overlay showing crack-focused regions
- Side-by-side model comparison (DualAttn vs YOLO)
- Ensemble prediction mode
- Full evaluation dashboard (all Phase 5 & 6 charts)
- About page with model specs and evaluation rubric

---

## Acknowledgements

This project was developed as part of the Machine Learning course at the **University of Engineering and Technology (UET), Lahore**.

Deep thanks to **Prof. Dr. Muhammad Usman Ghani Khan** and **Sir Waseem** for their guidance, feedback, and the high standard they set throughout the course.

Built in collaboration with my teammate **Baksh Elahi**, whose contributions to model optimization and the deployment pipeline were integral to this project.

---

## Authors

- **Fatime** — 2023-CS-118, UET Lahore
- **Baksh Elahi** — UET Lahore

---

## License

This project is released for academic and research use. Model weights are provided for non-commercial use only. The SDNET2018 dataset is subject to its own license on Kaggle.
