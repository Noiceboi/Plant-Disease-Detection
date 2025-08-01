#!/usr/bin/env python3
"""
Dataset Exploration Script for Apple Disease Detection
Khám phá dataset bệnh lá cây táo
"""

import os
import matplotlib.pyplot as plt
from collections import defaultdict
import random

def explore_apple_dataset():
    """
    Khám phá dataset bệnh lá cây táo với yêu cầu EfficientNetB0
    """
    print("=" * 60)
    print("🍎 APPLE DISEASE DATASET EXPLORATION FOR EFFICIENTNETB0")
    print("=" * 60)
    
    # Đường dẫn tới dataset training và validation
    train_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
    valid_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/valid"
    test_path = "archive/test/test"
    
    if not os.path.exists(train_path):
        print("❌ Training dataset không tìm thấy!")
        return
    
    if not os.path.exists(valid_path):
        print("❌ Validation dataset không tìm thấy!")
        return
    
    # Tìm các class của Apple (4 classes chính)
    apple_classes = ['Apple___healthy', 'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust']
    
    
    print(f"📊 THỐNG KÊ DATASET CHO EFFICIENTNETB0:")
    print(f"   Target classes: {len(apple_classes)} (4 classes)")
    print(f"   Input size: 224x224x3 (RGB)")
    print(f"   Architecture: EfficientNetB0 + Custom Head")
    print()
    
    # Thống kê chi tiết cho Apple classes (train và valid)
    train_stats = {}
    valid_stats = {}
    total_train_images = 0
    total_valid_images = 0
    
    print("🍎 CHI TIẾT APPLE DISEASE CLASSES:")
    print("-" * 80)
    print(f"{'CLASS NAME':<25} {'TRAIN':<10} {'VALID':<10} {'50% TRAIN':<12} {'50% VALID':<12}")
    print("-" * 80)
    
    
    for apple_class in apple_classes:
        # Train data
        train_class_path = os.path.join(train_path, apple_class) 
        train_image_files = [f for f in os.listdir(train_class_path) 
                           if f.lower().endswith('.jpg')] if os.path.exists(train_class_path) else []
        train_count = len(train_image_files)
        train_stats[apple_class] = train_count
        total_train_images += train_count
        
        # Valid data
        valid_class_path = os.path.join(valid_path, apple_class)
        valid_image_files = [f for f in os.listdir(valid_class_path) 
                           if f.lower().endswith('.jpg')] if os.path.exists(valid_class_path) else []
        valid_count = len(valid_image_files)
        valid_stats[apple_class] = valid_count
        total_valid_images += valid_count
        
        # Tính 50% để sử dụng
        train_50_percent = train_count // 2
        valid_50_percent = valid_count // 2
        
        # Phân tích tên class
        disease_name = apple_class.replace('Apple___', '').replace('_', ' ')
        print(f"   {disease_name:<24} {train_count:<10} {valid_count:<10} {train_50_percent:<12} {valid_50_percent:<12}")
    
    
    print("-" * 80)
    print(f"   📊 TỔNG KẾT:")
    print(f"      Total Train: {total_train_images} ảnh (sẽ dùng ~{total_train_images // 2})")
    print(f"      Total Valid: {total_valid_images} ảnh (sẽ dùng ~{total_valid_images // 2})")
    print()
    
    # Phân tích cân bằng dữ liệu
    print("⚖️  PHÂN TÍCH CÂN BẰNG DỮ LIỆU:")
    train_values = list(train_stats.values())
    valid_values = list(valid_stats.values())
    
    train_min, train_max = min(train_values), max(train_values)
    valid_min, valid_max = min(valid_values), max(valid_values)
    
    train_imbalance_ratio = train_max / train_min if train_min > 0 else 0
    valid_imbalance_ratio = valid_max / valid_min if valid_min > 0 else 0
    
    print(f"   Train: Min={train_min}, Max={train_max}, Ratio={train_imbalance_ratio:.2f}")
    print(f"   Valid: Min={valid_min}, Max={valid_max}, Ratio={valid_imbalance_ratio:.2f}")
    
    if train_imbalance_ratio > 2.0 or valid_imbalance_ratio > 2.0:
        print("   ⚠️  Cảnh báo: Dữ liệu mất cân bằng! Cần áp dụng class weights hoặc resampling")
    else:
        print("   ✅ Dữ liệu tương đối cân bằng")
    
    print()
    print("=" * 60)
    print("🏗️  KIẾN TRÚC EFFICIENTNETB0 CHO APPLE DISEASE DETECTION")
    print("=" * 60)
    
    print("📋 THIẾT KẾ MÔ HÌNH:")
    print("   1. Input Layer: (224, 224, 3) - RGB images")
    print("   2. EfficientNetB0 Base (frozen): Feature extraction")
    print("   3. GlobalAveragePooling2D: Dimensionality reduction")
    print("   4. Dropout(0.4): Regularization") 
    print("   5. Dense(4, softmax): Classification layer")
    print()
    
    print("🎯 CÁC CLASSES CẦN PHÂN LOẠI:")
    for i, apple_class in enumerate(apple_classes):
        disease_name = apple_class.replace('Apple___', '').replace('_', ' ')
        print(f"   Class {i}: {disease_name}")
    
    print()
    print("⚙️  THAM SỐ HUẤN LUYỆN ĐỀ XUẤT:")
    print("   - Loss Function: CategoricalCrossentropy")
    print("   - Optimizer: Adam (learning_rate=0.001)")
    print("   - Metrics: Accuracy, Precision, Recall, F1-Score")
    print("   - Batch Size: 32")
    print("   - Epochs: 50-100 (với EarlyStopping)")
    print("   - Data Augmentation: Rotation, Flip, Zoom, Brightness")
    
    return {
        'train_stats': train_stats,
        'valid_stats': valid_stats,
        'apple_classes': apple_classes,
        'total_train': total_train_images,
        'total_valid': total_valid_images,
        'recommended_train_size': total_train_images // 2,
        'recommended_valid_size': total_valid_images // 2
    }
    
    # Gợi ý cho dự án
    print()
    print("=" * 60)
    print("💡 GỢI Ý CHO DỰ ÁN NHẬN DIỆN BỆNH LÁ CÂY TÁO")
    print("=" * 60)
    
    print("1. 🎯 Mục tiêu: Phân loại 4 loại chính:")
    for apple_class in apple_classes:
        disease_name = apple_class.replace('Apple___', '').replace('_', ' ')
        print(f"   - {disease_name}")
    
    print()
    print("2. 📈 Kế hoạch phát triển model:")
    print("   - Sử dụng Transfer Learning với ResNet/EfficientNet")
    print("   - Data Augmentation để tăng độ đa dạng")
    print("   - Train/Validation split 80/20")
    print("   - Sử dụng GPU để tăng tốc training")
    
    print()
    print("3. 🔧 Các thư viện cần thiết:")
    print("   - PyTorch (đã cài)")
    print("   - Torchvision (đã cài)")
    print("   - OpenCV (đã cài)")
    print("   - Matplotlib (đã cài)")
    print("   - PIL/Pillow (đã cài)")
    
    print()
    print("4. 📋 Các bước tiếp theo:")
    print("   - Tạo Dataset loader")
    print("   - Thiết kế CNN architecture")
    print("   - Implement training loop")
    print("   - Evaluation và testing")
    print("   - Model deployment")

def show_sample_images():
    """
    Hiển thị một số ảnh mẫu từ dataset
    """
    try:
        import cv2
        import numpy as np
        
        train_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
        apple_classes = [d for d in os.listdir(train_path) 
                        if os.path.isdir(os.path.join(train_path, d)) and d.startswith('Apple')]
        
        if len(apple_classes) == 0:
            print("❌ Không tìm thấy Apple classes")
            return
        
        print()
        print("🖼️  HIỂN THỊ ẢNH MẪU:")
        print("-" * 40)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Apple Disease Dataset - Sample Images', fontsize=16)
        
        for i, apple_class in enumerate(apple_classes[:4]):  # Chỉ lấy 4 class đầu
            class_path = os.path.join(train_path, apple_class)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if image_files:
                # Chọn ngẫu nhiên 1 ảnh
                sample_image = random.choice(image_files)
                img_path = os.path.join(class_path, sample_image)
                
                # Đọc và hiển thị ảnh
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                row, col = i // 2, i % 2
                axes[row, col].imshow(img_rgb)
                axes[row, col].set_title(apple_class.replace('Apple___', '').replace('_', ' '), 
                                       fontsize=12, fontweight='bold')
                axes[row, col].axis('off')
                
                print(f"   {apple_class}: {sample_image}")
        
        plt.tight_layout()
        plt.savefig('apple_disease_samples.png', dpi=150, bbox_inches='tight')
        print("\n✅ Ảnh mẫu đã được lưu: apple_disease_samples.png")
        
    except ImportError as e:
        print(f"⚠️  Không thể hiển thị ảnh: {e}")
        print("   Vui lòng cài đặt opencv-python: pip install opencv-python")

if __name__ == "__main__":
    dataset_info = explore_apple_dataset()
    
    print()
    print("=" * 60)
    print("🚀 DATASET ANALYSIS COMPLETED!")
    print("=" * 60)
    print(f"✅ Ready for EfficientNetB0 implementation")
    print(f"✅ Total samples available: {dataset_info['total_train'] + dataset_info['total_valid']}")
    print(f"✅ Recommended usage: {dataset_info['recommended_train_size'] + dataset_info['recommended_valid_size']} (50%)")
    print(f"✅ Input shape: (224, 224, 3)")
    print(f"✅ Number of classes: {len(dataset_info['apple_classes'])}")
