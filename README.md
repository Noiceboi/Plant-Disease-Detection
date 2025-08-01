# Plant Disease Detection using Deep Learning

A comprehensive deep learning project for plant disease classification using state-of-the-art CNN architectures. This project implements multiple models to detect diseases in different plant species with high accuracy.

## 🌱 Project Overview

This repository contains implementations of various deep learning models for plant disease detection, focusing on:
- **Apple Leaf Disease Detection** using EfficientNetB0
- **Corn (Maize) Leaf Disease Detection** using MobileNetV2

## 📊 Dataset Information

### Dataset Source
- **New Plant Diseases Dataset (Augmented)** from Plant Village
- Total classes: 38 different plant disease categories
- Dataset structure: Training and Validation splits
- Image format: JPG/JPEG, RGB format

### Data Distribution

#### Apple Disease Classes (4 classes)
- **Apple Scab**: 1,645 train + 411 validation images
- **Black Rot**: 1,911 train + 477 validation images  
- **Cedar Apple Rust**: 1,760 train + 440 validation images
- **Healthy**: 1,645 train + 411 validation images
- **Total**: 6,961 train + 1,739 validation images

#### Corn Disease Classes (4 classes)
- **Cercospora Leaf Spot**: 1,642 train + 410 validation images
- **Common Rust**: 1,907 train + 477 validation images
- **Healthy**: 1,859 train + 465 validation images
- **Northern Leaf Blight**: 1,908 train + 477 validation images
- **Total**: 7,316 train + 1,829 validation images

## 🚀 Models Implemented

### 1. EfficientNetB0 for Apple Disease Detection

**Architecture:**
```
Input (224×224×3) → EfficientNetB0 Base (frozen) → GlobalAveragePooling2D → Dropout(0.4) → Dense(4, softmax)
```

**Training Configuration:**
- Optimizer: Adam with learning rate 0.001
- Loss Function: Categorical Crossentropy
- Batch Size: 32
- Early Stopping: Patience 10
- Data Usage: 50% of available training data

**Results:**
- **Final Accuracy: 97.32%** (945/971 samples)
- Training completed with early stopping after 31 epochs
- Best validation loss: 0.0558

**Per-Class Performance:**
- Apple Scab: Precision 0.9608, Recall 0.9608, F1-Score 0.9608
- Black Rot: Precision 0.9790, Recall 0.9748, F1-Score 0.9769
- Cedar Apple Rust: Precision 0.9732, Recall 0.9818, F1-Score 0.9775
- Healthy: Precision 0.9804, Recall 0.9608, F1-Score 0.9705

### 2. MobileNetV2 for Corn Disease Detection

**Architecture:**
```
Input (224×224×3) → MobileNetV2 Base → GlobalAveragePooling2D → Dropout(0.3) → Dense(4, softmax)
```

**Two-Stage Training Strategy:**

**Stage 1: Feature Extraction**
- Base model frozen, only classification head trainable
- Learning rate: 1e-3
- Epochs: 15 (with early stopping)

**Stage 2: Fine-tuning**
- Top 10 layers unfrozen for fine-tuning
- Learning rate: 1e-5
- Epochs: 25 (with early stopping)

**Training Configuration:**
- Optimizer: Adam with ReduceLROnPlateau scheduler
- Loss Function: CrossEntropyLoss
- Batch Size: 32
- Data Usage: 100% of available data
- Data Augmentation: RandomHorizontalFlip, RandomRotation, ColorJitter

**Results:**
- Training in progress... ✅ Stage 1 & 2 completed
- Model files saved: `mobilenetv2_corn_stage1_best.pth`, `mobilenetv2_corn_stage2_best.pth`

## 🛠️ Technical Implementation

### Data Preprocessing & Augmentation

**Training Augmentation:**
- Resize to 256×256, then RandomResizedCrop to 224×224
- Random horizontal flip (p=0.5)
- Random rotation (±20 degrees)
- Color jittering (brightness, contrast, saturation, hue)
- Normalization with ImageNet statistics

**Validation Preprocessing:**
- Resize to 224×224
- Normalization with ImageNet statistics

### Hardware & Environment
- **GPU**: NVIDIA RTX 4070 SUPER (12GB VRAM)
- **CUDA**: Version 12.1
- **Framework**: PyTorch 2.5.1, TorchVision 0.20.1
- **Python Environment**: Anaconda `plantgpu` environment with Python 3.10.18

## 📁 Project Structure

```
Literature_review_Plant_disease_detection/
├── archive/                          # Dataset folder
│   ├── New Plant Diseases Dataset(Augmented)/
│   │   ├── train/                   # Training images
│   │   └── valid/                   # Validation images
│   └── test/                        # Test images
├── apple_disease_efficientnet.py    # EfficientNetB0 implementation
├── corn_disease_mobilenetv2.py      # MobileNetV2 implementation
├── efficientnet_apple_disease.pth   # Trained Apple model
├── mobilenetv2_corn_stage1_best.pth # Corn model Stage 1
├── mobilenetv2_corn_stage2_best.pth # Corn model Stage 2
├── confusion_matrix.png             # Apple results visualization
├── corn_confusion_matrix.png        # Corn results visualization
├── training_history.png             # Apple training history
├── check_cuda_environment.py        # Environment verification
├── quick_test.py                     # Comprehensive testing
└── README.md                         # This file
```

## 🔧 Installation & Usage

### Prerequisites
```bash
# Create conda environment
conda create -n plantgpu python=3.10
conda activate plantgpu

# Install PyTorch with CUDA support
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# Install additional dependencies
pip install scikit-learn matplotlib seaborn pillow pandas
```

### Running the Models

**Apple Disease Detection:**
```bash
python apple_disease_efficientnet.py
```

**Corn Disease Detection:**
```bash
python corn_disease_mobilenetv2.py
```

### Environment Testing:
```bash
python check_cuda_environment.py
python quick_test.py
```

## 📈 Training Methodology

### Transfer Learning Approach
Both models utilize transfer learning from ImageNet pre-trained weights:
- **Feature Extraction**: Frozen base model, train only classification head
- **Fine-tuning**: Unfreeze top layers for domain-specific adaptation

### Model Selection Rationale
- **EfficientNetB0**: Optimal balance of accuracy and efficiency for Apple classification
- **MobileNetV2**: Lightweight architecture suitable for mobile deployment for Corn classification

### Performance Monitoring
- Real-time accuracy and loss tracking
- Early stopping to prevent overfitting
- Learning rate scheduling for optimal convergence
- Comprehensive evaluation with classification reports and confusion matrices

## 🎯 Key Features

- **Robust Data Handling**: Handles corrupted/missing files gracefully
- **Comprehensive Evaluation**: Detailed metrics including precision, recall, F1-score
- **Visualization**: Training history plots and confusion matrices
- **Model Persistence**: Automatic saving of best models during training
- **Error Handling**: Comprehensive exception handling and logging

## 📚 Research & Literature

This project is part of a comprehensive literature review on plant disease detection methods. The implemented approaches represent state-of-the-art techniques in computer vision for agricultural applications.

### Key Research Areas:
- Transfer learning in agricultural domain
- Lightweight CNN architectures for mobile applications
- Data augmentation strategies for plant disease datasets
- Multi-stage training methodologies

## 🚀 Future Work

- [ ] Extend to additional plant species (tomato, grape, etc.)
- [ ] Implement ensemble methods combining multiple architectures
- [ ] Deploy models for real-time mobile application
- [ ] Investigate attention mechanisms for better interpretability
- [ ] Develop web API for model inference

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PlantVillage dataset for providing the comprehensive plant disease dataset
- PyTorch team for the excellent deep learning framework
- Research community for advancing plant disease detection methodologies

---

**Last Updated**: August 2, 2025  
**Status**: Active Development  
**Models**: 2 implemented, 1 fully trained, 1 in training
