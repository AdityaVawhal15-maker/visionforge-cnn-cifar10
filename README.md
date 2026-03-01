<div align="center">

# 🔬 VisionForge — CNN Image Recognition on CIFAR-10

**A Production-Quality Deep Learning Project for Image Classification**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Designed, trained, evaluated, and deployed — a complete AI engineering portfolio project.*

</div>

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Project Structure](#-project-structure)
- [Architecture](#-architecture)
- [Training Methodology](#-training-methodology)
- [Results & Comparison](#-results--comparison)
- [Quick Start](#-quick-start)
- [Deployment](#-deployment)
- [Advanced Features](#-advanced-features)
- [Future Improvements](#-future-improvements)

---

## 🎯 Problem Statement

Image classification is a fundamental task in computer vision. This project tackles the **CIFAR-10 benchmark** — classifying 60,000 32×32 color images into 10 categories:

| ✈️ Airplane | 🚗 Automobile | 🐦 Bird | 🐱 Cat | 🦌 Deer |
|:-----------:|:-------------:|:-------:|:------:|:-------:|
| 🐕 Dog | 🐸 Frog | 🐴 Horse | 🚢 Ship | 🚛 Truck |

**Goal:** Achieve **85%+ test accuracy** using custom CNN architectures and compare against transfer learning approaches.

---

## 📁 Project Structure

```
visionforge-cnn-cifar10/
│
├── configs/
│   └── default_config.yaml        # All hyperparameters
│
├── data/
│   └── dataset.py                 # Data loading, augmentation, splits
│
├── models/
│   ├── baseline_cnn.py            # Simple 2-layer CNN (baseline)
│   ├── deep_cnn.py                # Deep 6-layer CNN with BatchNorm
│   └── resnet_transfer.py         # Pretrained ResNet18 fine-tuning
│
├── training/
│   └── trainer.py                 # Training loop, validation, early stopping
│
├── evaluation/
│   └── evaluator.py               # Metrics, confusion matrix, classification report
│
├── utils/
│   ├── helpers.py                 # Device setup, seeds, logging, checkpoints
│   └── visualization.py           # Plots, confusion matrix, Grad-CAM
│
├── app/
│   └── streamlit_app.py           # Web deployment interface
│
├── train.py                       # Training CLI entry point
├── evaluate.py                    # Evaluation CLI entry point
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

---

## 🧠 Architecture

### 1. Baseline CNN (~70-75% accuracy)
A minimal architecture for benchmarking:
```
Input (3×32×32)
 → Conv2D(3→32, 3×3) → ReLU → MaxPool(2×2)
 → Conv2D(32→64, 3×3) → ReLU → MaxPool(2×2)
 → FC(4096→256) → ReLU → FC(256→10)
```

### 2. Deep CNN (Target: 85%+ accuracy) ⭐
Production-grade architecture with modern best practices:
```
Input (3×32×32)
 → [Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout(0.20)] × 32 filters
 → [Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout(0.25)] × 64 filters
 → [Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout(0.30)] × 128 filters
 → Global Average Pooling
 → FC(128→256) → BN → ReLU → Dropout(0.5) → FC(256→10)
```

**Key Features:**
- **Batch Normalization** — stabilizes training, enables higher learning rates
- **Progressive Dropout** — increasing regularization in deeper layers
- **Kaiming Initialization** — optimal weight initialization for ReLU networks
- **Global Average Pooling** — reduces parameters, prevents overfitting

### 3. ResNet18 Transfer Learning (~90%+ accuracy)
Fine-tuned pretrained ImageNet model:
- Modified first conv layer (3×3 kernel, stride 1) for 32×32 input
- Removed initial MaxPool (unsuitable for small images)
- Custom classifier head with Dropout

---

## 🏋️ Training Methodology

### Data Augmentation Pipeline
```
Training:  RandomCrop(32, pad=4) → HorizontalFlip → Rotation(±15°) → Normalize
Testing:   Normalize only
```

### Training Configuration
| Parameter | Value |
|-----------|-------|
| **Optimizer** | Adam (lr=0.001) / SGD (lr=0.01, momentum=0.9) |
| **Loss Function** | CrossEntropyLoss |
| **LR Scheduler** | CosineAnnealingLR |
| **Early Stopping** | Patience=15, min_delta=0.001 |
| **Batch Size** | 128 |
| **Weight Decay** | 1e-4 |
| **Data Split** | Train: 45K / Val: 5K / Test: 10K |

### Optimization Comparison
The project supports comparing **Adam vs SGD** optimizers:
- **Adam**: Adaptive learning rates, faster convergence
- **SGD + Nesterov Momentum**: Often better generalization with proper scheduling

---

## 📊 Results & Comparison

| Model | Optimizer | Test Accuracy | Parameters | Training Time |
|-------|-----------|:------------:|:----------:|:-------------:|
| Baseline CNN | Adam | ~72% | ~1.1M | ~5 min |
| **Deep CNN** | **Adam** | **~87%** | **~420K** | **~15 min** |
| Deep CNN | SGD | ~86% | ~420K | ~20 min |
| ResNet18 (fine-tuned) | Adam | ~91% | ~11.2M | ~25 min |

> **Note:** Results may vary with hardware and random seeds. Times measured on a CUDA GPU.

### Evaluation Metrics (Deep CNN)
- **Precision:** ~87%
- **Recall:** ~87%
- **F1-Score:** ~87%

---

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/yourusername/visionforge-cnn-cifar10.git
cd visionforge-cnn-cifar10

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Train a Model
```bash
# Train Deep CNN (recommended)
python train.py --model deep_cnn --epochs 50

# Train Baseline for comparison
python train.py --model baseline --epochs 30

# Train with SGD optimizer
python train.py --model deep_cnn --optimizer sgd --lr 0.01

# Transfer Learning with ResNet18
python train.py --model resnet18 --epochs 30 --lr 0.0005

# Custom config
python train.py --config configs/default_config.yaml
```

### 3. Evaluate
```bash
# Evaluate Deep CNN
python evaluate.py --model-path outputs/deep_cnn_adam/best_model.pth --model-type deep_cnn

# Evaluate with Grad-CAM visualizations
python evaluate.py --model-path outputs/deep_cnn_adam/best_model.pth --model-type deep_cnn --grad-cam
```

---

## 🌐 Deployment

### Streamlit Web App
```bash
streamlit run app/streamlit_app.py
```

**Features:**
- Upload any image for classification
- Select model architecture
- View top-5 predictions with confidence scores
- Clean, responsive UI

---

## 🔬 Advanced Features

### Hyperparameter Tuning
Modify `configs/default_config.yaml` or use CLI overrides:
```bash
python train.py --model deep_cnn --lr 0.0005 --batch_size 64 --epochs 100
```

### Optimizer Comparison
```bash
python train.py --model deep_cnn --optimizer adam --lr 0.001
python train.py --model deep_cnn --optimizer sgd --lr 0.01
```

### Grad-CAM Visualization
Understand what the model "sees" using gradient-weighted class activation maps:
```bash
python evaluate.py --model-path outputs/deep_cnn_adam/best_model.pth \
                   --model-type deep_cnn --grad-cam --num-gradcam 10
```

### Early Stopping & Checkpointing
- **Best model** saved automatically when validation accuracy improves
- **Early stopping** prevents overfitting by monitoring validation loss
- Training automatically restores best weights upon stopping

---

## 🔮 Future Improvements

- [ ] **Data Augmentation**: CutOut, MixUp, CutMix for stronger regularization
- [ ] **Architectures**: WideResNet, DenseNet, EfficientNet experiments
- [ ] **Knowledge Distillation**: Compress ResNet18 knowledge into smaller CNN
- [ ] **Quantization**: INT8 model for faster inference
- [ ] **ONNX Export**: Cross-platform model deployment
- [ ] **MLflow Integration**: Experiment tracking and model registry
- [ ] **Docker**: Containerized deployment
- [ ] **API Endpoint**: FastAPI REST interface for batch predictions
- [ ] **Adversarial Robustness**: FGSM/PGD attack evaluation

---

## 🛠️ Technical Stack

| Component | Technology |
|-----------|-----------|
| Framework | PyTorch 2.0+ |
| Data | torchvision CIFAR-10 |
| Metrics | scikit-learn |
| Visualization | matplotlib, seaborn |
| Deployment | Streamlit |
| Config | YAML |

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">
<strong>Built with ❤️ using PyTorch</strong>
<br>
<em>A serious AI portfolio project demonstrating CNN architecture design, deep learning optimization, model evaluation, and engineering best practices.</em>
</div>
