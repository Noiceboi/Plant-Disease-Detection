#!/usr/bin/env python3
"""
Apple Disease Detection using EfficientNetB0 with Transfer Learning
Phân loại bệnh lá cây táo sử dụng EfficientNetB0 với học chuyển giao

Classes:
- Apple___healthy (Class 0)
- Apple___Apple_scab (Class 1) 
- Apple___Black_rot (Class 2)
- Apple___Cedar_apple_rust (Class 3)
"""

import os
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import time

# Try importing optional libraries
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    print("⚠️  Seaborn not available, will use matplotlib only")
    HAS_SEABORN = False

try:
    from sklearn.metrics import classification_report, confusion_matrix
    HAS_SKLEARN = True
except ImportError:
    print("⚠️  Scikit-learn not available, will skip detailed metrics")
    HAS_SKLEARN = False

from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import torch.nn.functional as F

from PIL import Image

# Try importing OpenCV
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    print("⚠️  OpenCV not available, will use PIL only")
    HAS_CV2 = False

# Set random seeds for reproducibility
def set_random_seeds(seed=42):
    """Thiết lập random seeds để có thể tái tạo kết quả"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class AppleDataset(Dataset):
    """Custom Dataset cho Apple Disease Detection"""
    
    def __init__(self, data_dir, classes, transform=None, use_percentage=0.5):
        """
        Args:
            data_dir: Đường dẫn đến thư mục chứa dữ liệu
            classes: List các classes cần phân loại
            transform: Các phép biến đổi ảnh
            use_percentage: Tỷ lệ dữ liệu sử dụng (0.5 = 50%)
        """
        self.data_dir = data_dir
        self.classes = classes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.transform = transform
        self.use_percentage = use_percentage
        
        self.samples = []
        self._load_samples()
        
    def _load_samples(self):
        """Load và lấy mẫu dữ liệu theo tỷ lệ được chỉ định"""
        print(f"📂 Loading samples from {self.data_dir}")
        
        for class_name in self.classes:
            class_dir = os.path.join(self.data_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"❌ Warning: {class_dir} not found!")
                continue
                
            # Lấy tất cả file .jpg trong thư mục
            all_files = [f for f in os.listdir(class_dir) if f.lower().endswith('.jpg')]
            
            # Lấy mẫu theo tỷ lệ
            num_samples = int(len(all_files) * self.use_percentage)
            selected_files = random.sample(all_files, num_samples)
            
            class_idx = self.class_to_idx[class_name]
            
            for filename in selected_files:
                file_path = os.path.join(class_dir, filename)
                self.samples.append((file_path, class_idx))
                
            print(f"   {class_name}: {len(selected_files)}/{len(all_files)} samples")
            
        print(f"✅ Total samples loaded: {len(self.samples)}")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image if loading fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

class EfficientNetB0AppleClassifier(nn.Module):
    """EfficientNetB0 với Custom Classification Head cho Apple Disease Detection"""
    
    def __init__(self, num_classes=4, dropout_rate=0.4):
        super(EfficientNetB0AppleClassifier, self).__init__()
        
        try:
            # Load EfficientNetB0 pretrained model
            print("📥 Loading EfficientNetB0 pretrained weights...")
            self.efficientnet = models.efficientnet_b0(pretrained=True)
            print("✅ EfficientNetB0 loaded successfully")
        except Exception as e:
            print(f"⚠️  Error loading pretrained model: {e}")
            print("   Loading model without pretrained weights...")
            self.efficientnet = models.efficientnet_b0(pretrained=False)
        
        # Freeze the base model
        for param in self.efficientnet.parameters():
            param.requires_grad = False
            
        # Get the number of features from the last layer
        num_features = self.efficientnet.classifier[1].in_features
        
        # Replace the classifier with our custom head
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, num_classes)
        )
        
        # Unfreeze the classifier
        for param in self.efficientnet.classifier.parameters():
            param.requires_grad = True
            
        print(f"✅ Custom classification head created with {num_classes} classes")
            
    def forward(self, x):
        return self.efficientnet(x)

def get_transforms():
    """Tạo data transforms cho training và validation"""
    
    # Training transforms với data augmentation
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet stats
    ])
    
    # Validation transforms không có augmentation
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_data_loaders(train_dir, val_dir, apple_classes, batch_size=32, use_percentage=0.5):
    """Tạo DataLoaders cho training và validation"""
    
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = AppleDataset(
        train_dir, apple_classes, train_transform, use_percentage
    )
    val_dataset = AppleDataset(
        val_dir, apple_classes, val_transform, use_percentage
    )
    
    # Create data loaders (num_workers=0 for Windows compatibility)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=0, pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, train_dataset, val_dataset

def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=0.001, device='cuda'):
    """Huấn luyện mô hình EfficientNetB0"""
    
    print("🚀 Starting EfficientNetB0 Training...")
    print(f"   Device: {device}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Learning Rate: {learning_rate}")
    print(f"   Batch Size: {train_loader.batch_size}")
    
    # Loss function và optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Tracking variables
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    early_stopping_patience = 10
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 50 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        # Calculate metrics
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        # Store metrics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f'✅ New best model saved! Val Loss: {best_val_loss:.4f}')
        else:
            patience_counter += 1
            
        epoch_time = time.time() - start_time
        
        print(f'Epoch [{epoch+1}/{num_epochs}] ({epoch_time:.1f}s)')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'  Patience: {patience_counter}/{early_stopping_patience}')
        print('-' * 50)
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f'🛑 Early stopping triggered after {epoch+1} epochs')
            break
    
    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)
        print(f'✅ Best model loaded with validation loss: {best_val_loss:.4f}')
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'best_val_loss': best_val_loss
    }

def evaluate_model(model, val_loader, apple_classes, device='cuda'):
    """Đánh giá mô hình và tạo confusion matrix"""
    
    print("📊 Evaluating model performance...")
    
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate basic accuracy
    correct = sum(p == l for p, l in zip(all_predictions, all_labels))
    total = len(all_labels)
    accuracy = 100.0 * correct / total
    print(f"\n📈 OVERALL ACCURACY: {accuracy:.2f}% ({correct}/{total})")
    
    # Classification report if sklearn available
    if HAS_SKLEARN:
        class_names = [cls.replace('Apple___', '').replace('_', ' ') for cls in apple_classes]
        report = classification_report(all_labels, all_predictions, 
                                     target_names=class_names, digits=4)
        print("\n📈 DETAILED CLASSIFICATION REPORT:")
        print("=" * 60)
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        
        if HAS_SEABORN:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=class_names, yticklabels=class_names)
        else:
            # Use matplotlib imshow if seaborn not available
            plt.imshow(cm, interpolation='nearest', cmap='Blues')
            plt.colorbar()
            
            # Add text annotations
            for i in range(len(class_names)):
                for j in range(len(class_names)):
                    plt.text(j, i, str(cm[i, j]), ha='center', va='center')
                    
            plt.xticks(range(len(class_names)), class_names, rotation=45)
            plt.yticks(range(len(class_names)), class_names)
        
        plt.title('Confusion Matrix - Apple Disease Classification')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✅ Confusion matrix saved as 'confusion_matrix.png'")
        
        return all_predictions, all_labels, cm
    else:
        # Basic evaluation without sklearn
        print("\n📈 PER-CLASS ACCURACY:")
        class_names = [cls.replace('Apple___', '').replace('_', ' ') for cls in apple_classes]
        for i, class_name in enumerate(class_names):
            class_correct = sum(1 for p, l in zip(all_predictions, all_labels) if l == i and p == i)
            class_total = sum(1 for l in all_labels if l == i)
            class_acc = 100.0 * class_correct / class_total if class_total > 0 else 0
            print(f"   {class_name}: {class_acc:.2f}% ({class_correct}/{class_total})")
        
        return all_predictions, all_labels, None

def plot_training_history(history):
    """Vẽ biểu đồ quá trình training"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    epochs = range(1, len(history['train_losses']) + 1)
    ax1.plot(epochs, history['train_losses'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_losses'], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_accuracies'], 'b-', label='Training Accuracy')
    ax2.plot(epochs, history['val_accuracies'], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("✅ Training history saved as 'training_history.png'")

def main():
    """Main function để chạy toàn bộ pipeline"""
    
    print("=" * 80)
    print("🍎 APPLE DISEASE DETECTION WITH EFFICIENTNETB0")
    print("=" * 80)
    
    # Set random seeds
    set_random_seeds(42)
    
    # Check GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Define paths and classes
    train_dir = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
    val_dir = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/valid"
    
    apple_classes = [
        'Apple___healthy',
        'Apple___Apple_scab', 
        'Apple___Black_rot',
        'Apple___Cedar_apple_rust'
    ]
    
    # Hyperparameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    USE_PERCENTAGE = 0.5  # 50% of data
    
    print(f"📊 Configuration:")
    print(f"   Classes: {len(apple_classes)}")
    print(f"   Data usage: {USE_PERCENTAGE*100}%")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Max epochs: {NUM_EPOCHS}")
    
    # Create data loaders
    print("\n📂 Creating data loaders...")
    train_loader, val_loader, train_dataset, val_dataset = create_data_loaders(
        train_dir, val_dir, apple_classes, BATCH_SIZE, USE_PERCENTAGE
    )
    
    print(f"✅ Training samples: {len(train_dataset)}")
    print(f"✅ Validation samples: {len(val_dataset)}")
    
    # Create model
    print("\n🏗️ Creating EfficientNetB0 model...")
    model = EfficientNetB0AppleClassifier(num_classes=len(apple_classes))
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✅ Model created successfully!")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Train model
    print("\n🚀 Starting training...")
    history = train_model(model, train_loader, val_loader, NUM_EPOCHS, LEARNING_RATE, device)
    
    # Save model
    torch.save(model.state_dict(), 'efficientnet_apple_disease.pth')
    print("✅ Model saved as 'efficientnet_apple_disease.pth'")
    
    # Evaluate model
    print("\n📊 Final evaluation...")
    predictions, labels, cm = evaluate_model(model, val_loader, apple_classes, device)
    
    # Plot training history
    plot_training_history(history)
    
    print("\n=" * 80)
    print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("📁 Generated files:")
    print("   - efficientnet_apple_disease.pth (trained model)")
    print("   - confusion_matrix.png (evaluation results)")
    print("   - training_history.png (training progress)")
    
    return model, history, predictions, labels

if __name__ == "__main__":
    model, history, predictions, labels = main()
