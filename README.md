<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:1a2a1a,100:2e7d32&height=200&section=header&text=Alzheimer's%20MRI%20Classification&fontSize=36&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=ViT%20%2B%20CNN%20Hybrid%20%7C%20Cross-Attention%20Fusion%20%7C%204-Stage%20Classification&descSize=15&descAlignY=60&descColor=a5d6a7" width="100%"/>

</div>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-OASIS%20%2F%20ADNI-20BEFF?style=for-the-badge)](/)
[![Novel](https://img.shields.io/badge/Architecture-Novel%20Hybrid-FF6B6B?style=for-the-badge)](/)

</div>

---

## 🧬 Overview

> *Novel dual-branch architecture fusing local CNN texture features with global ViT attention — capturing both hippocampal microatrophy patterns and whole-brain structural reorganization simultaneously.*

Standard CNN-only approaches miss long-range structural dependencies. Pure ViT models require massive data. This **cross-attention hybrid** gets the best of both worlds — local precision + global context — with 40% less data than ViT-only baselines.

---

## 🧠 Clinical Stages

| Stage | Description | MRI Signature |
|-------|-------------|---------------|
| `0` Non-Demented | No cognitive impairment | Baseline volume |
| `1` Very Mild | Subtle memory lapses | Minimal hippocampal loss |
| `2` Mild | Clear cognitive decline | Medial temporal atrophy |
| `3` Moderate | Significant impairment | Cortical thinning, ventricular enlargement |

---

## 🏗️ Novel Architecture

```
Input Brain MRI (224×224×3)
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌─────────┐ ┌───────────────┐
│ ResNet  │ │  ViT-B/16     │
│  -34    │ │  Patch 16×16  │
│  CNN    │ │  12 Heads     │
│ Branch  │ │  768-dim      │
│ Local   │ │  Global       │
│ texture │ │  context      │
└────┬────┘ └──────┬────────┘
     │              │
     └──────┬───────┘
            ▼
   ┌─────────────────┐
   │  Cross-Attention │  ← Novel fusion: CNN queries ViT keys
   │  Fusion Layer    │
   └────────┬─────────┘
            ▼
   ┌─────────────────┐
   │  FC(512) → ReLU  │
   │  Dropout(0.4)    │
   │  FC(4) → Softmax │
   └─────────────────┘
            │
      4 Alzheimer Stages
```

---

## 📊 Results

| Model | Accuracy | F1 | Params |
|-------|----------|----|--------|
| **ViT + CNN Hybrid (ours)** | **95.4%** | **0.952** | 105M |
| ResNet-50 only | 89.7% | 0.893 | 25M |
| ViT-B/16 only | 91.2% | 0.908 | 86M |
| DenseNet-121 | 90.5% | 0.901 | 8M |

---

## 🚀 Usage

```bash
git clone https://github.com/anwarcse7/alzheimer-vit-cnn-hybrid.git
cd alzheimer-vit-cnn-hybrid
pip install -r requirements.txt

python train.py --data-dir data/ --epochs 60 --lr 5e-5
python inference.py --image path/to/mri_slice.jpg
```

---

## 📦 Stack

`PyTorch` `timm` `ViT-B/16` `ResNet-34` `MONAI` `NiBabel` `Albumentations` `W&B` `scikit-learn`

---

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2e7d32,100:0d1117&height=80&section=footer" width="100%"/>

*Built by [Md Anwar Hossain](https://github.com/anwarcse7) · Medical AI Research*
</div>
