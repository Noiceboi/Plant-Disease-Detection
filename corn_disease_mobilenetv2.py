"""
Corn Disease Detection using MobileNetV2 with Two-Stage Training
================================================================

This script implements a comprehensive solution for corn leaf disease classification
using MobileNetV2 architecture with transfer learning approach.

Architecture Details:
- Base Model: MobileNetV2 (pre-trained on ImageNet, frozen initially)
- Custom Classification Head: GlobalAveragePooling2D → Dropout → Dense(4, softmax)
- Two-stage training: Feature Extraction → Fine-tuning

Classes:
1. Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
2. Corn_(maize)___Common_rust_
3. Corn_(maize)___healthy  
4. Corn_(maize)___Northern_Leaf_Blight

Author: GitHub Copilot
Date: August 2025
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Core ML libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from torchvision import models
from PIL import Image

# Optional visualization and metrics libraries
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    print("Warning: seaborn not available, some visualizations may be limited")
    SEABORN_AVAILABLE = False

try:
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.metrics import precision_recall_fscore_support
    SKLEARN_AVAILABLE = True
except ImportError:
    print("Warning: scikit-learn not available, detailed metrics will be limited")
    SKLEARN_AVAILABLE = False

def check_environment():
    """Verify the training environment setup"""
    print("=" * 60)
    print("🌽 CORN DISEASE DETECTION - MOBILENETV2 SETUP")
    print("=" * 60)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✅ CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"✅ CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"✅ PyTorch Version: {torch.__version__}")
    else:
        device = torch.device('cpu')
        print("⚠️  CUDA not available, using CPU")
    
    print(f"✅ Optional Libraries: sklearn={SKLEARN_AVAILABLE}, seaborn={SEABORN_AVAILABLE}")
    print("=" * 60)
    return device

class CornDataset(Dataset):
    """
    Custom Dataset for Corn Disease Classification
    
    Supports data augmentation for training and standard preprocessing for validation.
    Uses 50% of available data as requested for balanced training.
    """
    
    def __init__(self, root_dir, is_training=True, use_half_data=True, transform=None):
        self.root_dir = Path(root_dir)
        self.is_training = is_training
        self.transform = transform
        self.use_half_data = use_half_data
        
        # Define class mapping
        self.class_names = [
            'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
            'Corn_(maize)___Common_rust_',
            'Corn_(maize)___healthy',
            'Corn_(maize)___Northern_Leaf_Blight'
        ]
        
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.class_names)}
        self.idx_to_class = {idx: class_name for class_name, idx in self.class_to_idx.items()}
        
        # Load image paths and labels
        self.samples = []
        self._load_samples()
        
        print(f"📊 Dataset Statistics ({'Train' if is_training else 'Validation'}):")
        self._print_class_distribution()
    
    def _load_samples(self):
        """Load image paths and corresponding labels"""
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"⚠️  Warning: Directory {class_dir} not found")
                continue
            
            # Get all image files with multiple extensions (case insensitive)
            image_files = []
            for extension in ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:
                image_files.extend(list(class_dir.glob(extension)))
            
            print(f"📁 Found {len(image_files)} images in {class_name.split('___')[1]}")
            
            # For corn dataset, use full data (100%) - no sampling needed
            # Skip the half-data sampling for better training
            
            # Filter out files that actually exist and are readable
            valid_files = []
            for img_path in image_files:
                try:
                    # Quick check if file exists and is accessible
                    if img_path.exists() and img_path.is_file():
                        # Try to get file size to ensure it's not corrupted
                        if img_path.stat().st_size > 0:
                            valid_files.append(img_path)
                except (OSError, IOError) as e:
                    print(f"⚠️  Skipping unreadable file: {img_path}")
                    continue
            
            print(f"✅ Valid files: {len(valid_files)} / {len(image_files)} in {class_name.split('___')[1]}")
            
            # Add valid samples to dataset
            for img_path in valid_files:
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
        
        # Shuffle samples
        np.random.seed(42)
        np.random.shuffle(self.samples)
    
    def _print_class_distribution(self):
        """Print class distribution statistics"""
        class_counts = {}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        total_samples = len(self.samples)
        for class_name, count in class_counts.items():
            percentage = (count / total_samples) * 100
            print(f"   {class_name.split('___')[1]}: {count} images ({percentage:.1f}%)")
        print(f"   Total: {total_samples} images")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            # Load and convert image with better error handling
            image = Image.open(img_path).convert('RGB')
            
            # Verify image is loaded properly
            if image.size[0] == 0 or image.size[1] == 0:
                raise ValueError(f"Invalid image dimensions: {image.size}")
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
            
            return image, label
            
        except Exception as e:
            print(f"⚠️  Error loading image {img_path}: {e}")
            # Return a black image as fallback (ensure it works with transforms)
            fallback_image = Image.new('RGB', (224, 224), (0, 0, 0))
            if self.transform:
                fallback_image = self.transform(fallback_image)
            else:
                # Convert to tensor manually if no transform
                fallback_image = torch.zeros(3, 224, 224)
            return fallback_image, label

def get_data_transforms():
    """
    Define data transformation pipelines for training and validation
    
    Training transforms include data augmentation:
    - Random horizontal flip
    - Random rotation (15-20 degrees)
    - Random zoom/scale
    - Color jittering
    - Normalization to ImageNet standards
    """
    
    # Training transforms with data augmentation
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Validation transforms (no augmentation)
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

class MobileNetV2CornClassifier(nn.Module):
    """
    MobileNetV2-based Corn Disease Classifier
    
    Architecture:
    1. Input Layer: (224, 224, 3)
    2. MobileNetV2 Base (frozen initially): Feature extraction
    3. GlobalAveragePooling2D: Convert feature maps to vector
    4. Dropout: Regularization (0.2-0.4)
    5. Dense Output: 4 classes with softmax activation
    """
    
    def __init__(self, num_classes=4, dropout_rate=0.3, freeze_base=True):
        super(MobileNetV2CornClassifier, self).__init__()
        
        # Load pre-trained MobileNetV2
        self.base_model = models.mobilenet_v2(pretrained=True)
        
        # Remove the final classifier
        self.features = self.base_model.features
        
        # Freeze base model layers initially
        if freeze_base:
            for param in self.features.parameters():
                param.requires_grad = False
            print("🔒 Base model layers frozen for initial training")
        
        # Custom classification head
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(1280, num_classes)  # MobileNetV2 outputs 1280 features
        
        print(f"🏗️  Model Architecture:")
        print(f"   - Base: MobileNetV2 (ImageNet pre-trained)")
        print(f"   - Classification Head: GlobalAvgPool → Dropout({dropout_rate}) → Dense({num_classes})")
        print(f"   - Total Parameters: {self.count_parameters():,}")
    
    def forward(self, x):
        # Extract features using MobileNetV2 backbone
        x = self.features(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        
        # Classification head
        x = self.dropout(x)
        x = self.classifier(x)
        
        return x
    
    def unfreeze_top_layers(self, num_layers=10):
        """
        Unfreeze the last few layers of the base model for fine-tuning
        
        Args:
            num_layers (int): Number of top layers to unfreeze
        """
        # Get all feature layers
        feature_layers = list(self.features.children())
        
        # Unfreeze the last num_layers
        layers_to_unfreeze = feature_layers[-num_layers:]
        
        for layer in layers_to_unfreeze:
            for param in layer.parameters():
                param.requires_grad = True
        
        print(f"🔓 Unfroze top {num_layers} layers for fine-tuning")
    
    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class CornTrainer:
    """
    Two-Stage Training Manager for Corn Disease Classification
    
    Stage 1: Feature Extraction (base model frozen)
    Stage 2: Fine-tuning (top layers unfrozen with lower learning rate)
    """
    
    def __init__(self, model, train_loader, val_loader, device, num_classes=4):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_classes = num_classes
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'stage': []
        }
        
        # Class names for evaluation
        self.class_names = [
            'Cercospora_leaf_spot',
            'Common_rust',
            'Healthy',
            'Northern_Leaf_Blight'
        ]
    
    def train_stage1(self, epochs=10, learning_rate=1e-3):
        """
        Stage 1: Feature Extraction Training
        Train only the custom classification head while keeping base model frozen
        """
        print("\n" + "="*60)
        print("🚀 STAGE 1: FEATURE EXTRACTION TRAINING")
        print("="*60)
        print(f"📋 Configuration:")
        print(f"   - Epochs: {epochs}")
        print(f"   - Learning Rate: {learning_rate}")
        print(f"   - Base Model: Frozen")
        print(f"   - Trainable Parameters: {self.model.count_parameters():,}")
        
        # Setup optimizer and loss function
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
        
        best_val_acc = 0.0
        patience_counter = 0
        patience = 7
        
        for epoch in range(epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(criterion, optimizer)
            
            # Validation phase
            val_loss, val_acc = self._validate_epoch(criterion)
            
            # Update learning rate scheduler
            scheduler.step(val_loss)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['stage'].append('Stage1')
            
            # Print progress
            print(f"Epoch {epoch+1:2d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")
            
            # Early stopping and best model saving
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(), 'mobilenetv2_corn_stage1_best.pth')
                print(f"💾 New best model saved! Val Acc: {val_acc:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"⏰ Early stopping triggered after {epoch+1} epochs")
                    break
        
        print(f"✅ Stage 1 completed! Best validation accuracy: {best_val_acc:.2f}%")
        
        # Load best model
        self.model.load_state_dict(torch.load('mobilenetv2_corn_stage1_best.pth'))
        return best_val_acc
    
    def train_stage2(self, epochs=20, learning_rate=1e-5, unfreeze_layers=10):
        """
        Stage 2: Fine-tuning Training
        Unfreeze top layers and train with very low learning rate
        """
        print("\n" + "="*60)
        print("🎯 STAGE 2: FINE-TUNING TRAINING")
        print("="*60)
        
        # Unfreeze top layers
        self.model.unfreeze_top_layers(unfreeze_layers)
        
        print(f"📋 Configuration:")
        print(f"   - Epochs: {epochs}")
        print(f"   - Learning Rate: {learning_rate}")
        print(f"   - Unfrozen Layers: {unfreeze_layers}")
        print(f"   - Trainable Parameters: {self.model.count_parameters():,}")
        
        # Setup optimizer and loss function with lower learning rate
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        best_val_acc = 0.0
        patience_counter = 0
        patience = 10
        
        for epoch in range(epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(criterion, optimizer)
            
            # Validation phase  
            val_loss, val_acc = self._validate_epoch(criterion)
            
            # Update learning rate scheduler
            scheduler.step(val_loss)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['stage'].append('Stage2')
            
            # Print progress
            print(f"Epoch {epoch+1:2d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")
            
            # Early stopping and best model saving
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(), 'mobilenetv2_corn_stage2_best.pth')
                print(f"💾 New best model saved! Val Acc: {val_acc:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"⏰ Early stopping triggered after {epoch+1} epochs")
                    break
        
        print(f"✅ Stage 2 completed! Best validation accuracy: {best_val_acc:.2f}%")
        
        # Load best model
        self.model.load_state_dict(torch.load('mobilenetv2_corn_stage2_best.pth'))
        return best_val_acc
    
    def _train_epoch(self, criterion, optimizer):
        """Single training epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            loss = criterion(outputs, target)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def _validate_epoch(self, criterion):
        """Single validation epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                outputs = self.model(data)
                loss = criterion(outputs, target)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def evaluate_model(self):
        """
        Comprehensive model evaluation with detailed metrics
        """
        print("\n" + "="*60)
        print("📊 COMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Calculate overall accuracy
        accuracy = accuracy_score(all_targets, all_predictions) * 100
        print(f"🎯 Overall Accuracy: {accuracy:.2f}%")
        
        if SKLEARN_AVAILABLE:
            # Detailed classification report
            print("\n📋 Detailed Classification Report:")
            print("-" * 50)
            report = classification_report(all_targets, all_predictions, 
                                         target_names=self.class_names, 
                                         digits=4)
            print(report)
            
            # Confusion Matrix
            cm = confusion_matrix(all_targets, all_predictions)
            self._plot_confusion_matrix(cm)
            
            # Per-class metrics
            precision, recall, f1, support = precision_recall_fscore_support(
                all_targets, all_predictions, average=None
            )
            
            print("\n📈 Per-Class Detailed Metrics:")
            print("-" * 60)
            for i, class_name in enumerate(self.class_names):
                print(f"{class_name:25} | Precision: {precision[i]:.4f} | "
                      f"Recall: {recall[i]:.4f} | F1: {f1[i]:.4f} | "
                      f"Support: {support[i]:4d}")
        
        return accuracy
    
    def _plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        
        if SEABORN_AVAILABLE:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.class_names,
                       yticklabels=self.class_names)
        else:
            plt.imshow(cm, interpolation='nearest', cmap='Blues')
            plt.colorbar()
            tick_marks = np.arange(len(self.class_names))
            plt.xticks(tick_marks, self.class_names, rotation=45)
            plt.yticks(tick_marks, self.class_names)
            
            # Add text annotations
            thresh = cm.max() / 2.
            for i, j in np.ndindex(cm.shape):
                plt.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.title('Confusion Matrix - Corn Disease Classification')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig('corn_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("💾 Confusion matrix saved as 'corn_confusion_matrix.png'")
    
    def plot_training_history(self):
        """Plot training history for both stages"""
        if not self.history['train_loss']:
            print("No training history to plot")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Find stage transition point
        stage1_epochs = len([s for s in self.history['stage'] if s == 'Stage1'])
        
        # Training Loss
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss')
        if stage1_epochs < len(epochs):
            ax1.axvline(x=stage1_epochs, color='r', linestyle='--', alpha=0.7, label='Stage Transition')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Validation Loss
        ax2.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss')
        if stage1_epochs < len(epochs):
            ax2.axvline(x=stage1_epochs, color='r', linestyle='--', alpha=0.7, label='Stage Transition')
        ax2.set_title('Validation Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Training Accuracy
        ax3.plot(epochs, self.history['train_acc'], 'b-', label='Training Accuracy')
        if stage1_epochs < len(epochs):
            ax3.axvline(x=stage1_epochs, color='r', linestyle='--', alpha=0.7, label='Stage Transition')
        ax3.set_title('Training Accuracy')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy (%)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Validation Accuracy
        ax4.plot(epochs, self.history['val_acc'], 'r-', label='Validation Accuracy')
        if stage1_epochs < len(epochs):
            ax4.axvline(x=stage1_epochs, color='r', linestyle='--', alpha=0.7, label='Stage Transition')
        ax4.set_title('Validation Accuracy')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy (%)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle('MobileNetV2 Corn Disease Detection - Two-Stage Training History')
        plt.tight_layout()
        plt.savefig('corn_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("💾 Training history saved as 'corn_training_history.png'")
    
    def save_final_model(self, filename='mobilenetv2_corn_disease_final.pth'):
        """Save the final trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_architecture': 'MobileNetV2',
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'training_history': self.history,
            'timestamp': datetime.now().isoformat()
        }, filename)
        print(f"💾 Final model saved as '{filename}'")

def main():
    """
    Main training pipeline for Corn Disease Detection using MobileNetV2
    """
    # Environment setup
    device = check_environment()
    
    # Data paths
    train_dir = r"D:\Literature_review_Plant_disease_detection\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train"
    val_dir = r"D:\Literature_review_Plant_disease_detection\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid"
    
    # Verify paths exist
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not os.path.exists(val_dir):
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")
    
    print(f"📁 Training Data: {train_dir}")
    print(f"📁 Validation Data: {val_dir}")
    
    # Get data transforms
    train_transforms, val_transforms = get_data_transforms()
    
    # Create datasets (using full data for corn - 100%)
    train_dataset = CornDataset(train_dir, is_training=True, use_half_data=False, transform=train_transforms)
    val_dataset = CornDataset(val_dir, is_training=False, use_half_data=False, transform=val_transforms)
    
    # Create data loaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=4, pin_memory=True)
    
    print(f"🔄 Batch size: {batch_size}")
    print(f"🔄 Train batches: {len(train_loader)}")
    print(f"🔄 Validation batches: {len(val_loader)}")
    
    # Create model
    model = MobileNetV2CornClassifier(num_classes=4, dropout_rate=0.3, freeze_base=True)
    
    # Create trainer
    trainer = CornTrainer(model, train_loader, val_loader, device, num_classes=4)
    
    try:
        # Stage 1: Feature Extraction Training
        stage1_acc = trainer.train_stage1(epochs=15, learning_rate=1e-3)
        
        # Stage 2: Fine-tuning Training
        stage2_acc = trainer.train_stage2(epochs=25, learning_rate=1e-5, unfreeze_layers=10)
        
        # Final evaluation
        final_acc = trainer.evaluate_model()
        
        # Plot training history
        trainer.plot_training_history()
        
        # Save final model
        trainer.save_final_model()
        
        # Summary
        print("\n" + "="*60)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"📈 Stage 1 Best Accuracy: {stage1_acc:.2f}%")
        print(f"📈 Stage 2 Best Accuracy: {stage2_acc:.2f}%")
        print(f"📈 Final Validation Accuracy: {final_acc:.2f}%")
        print(f"💾 Model saved as: mobilenetv2_corn_disease_final.pth")
        print(f"🖼️  Visualizations: corn_confusion_matrix.png, corn_training_history.png")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        trainer.save_final_model('mobilenetv2_corn_interrupted.pth')
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    print("🌽 Corn Disease Detection training session completed!")

if __name__ == "__main__":
    main()
