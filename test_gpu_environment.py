#!/usr/bin/env python3
"""
GPU Test Script for Plant Disease Detection Project
Kiểm tra GPU và môi trường PyTorch
"""

import sys
print("=" * 60)
print("PLANT DISEASE DETECTION - GPU ENVIRONMENT TEST")
print("=" * 60)

# Test 1: Python version
print(f"🐍 Python version: {sys.version}")
print()

# Test 2: Import necessary libraries
try:
    import torch
    print("✅ PyTorch imported successfully")
    print(f"   PyTorch version: {torch.__version__}")
except ImportError as e:
    print(f"❌ PyTorch import failed: {e}")
    sys.exit(1)

try:
    import torchvision
    print(f"✅ TorchVision version: {torchvision.__version__}")
except ImportError as e:
    print(f"❌ TorchVision import failed: {e}")

try:
    import cv2
    print(f"✅ OpenCV version: {cv2.__version__}")
except ImportError as e:
    print(f"❌ OpenCV import failed: {e}")

try:
    import matplotlib
    print(f"✅ Matplotlib version: {matplotlib.__version__}")
except ImportError as e:
    print(f"❌ Matplotlib import failed: {e}")

try:
    import PIL
    print(f"✅ PIL (Pillow) version: {PIL.__version__}")
except ImportError as e:
    print(f"❌ PIL import failed: {e}")

try:
    import numpy as np
    print(f"✅ NumPy version: {np.__version__}")
except ImportError as e:
    print(f"❌ NumPy import failed: {e}")

print()
print("=" * 60)
print("🚀 GPU AVAILABILITY TEST")
print("=" * 60)

# Test 3: CUDA availability
if torch.cuda.is_available():
    print("✅ CUDA is available!")
    print(f"   CUDA version: {torch.version.cuda}")
    print(f"   Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
        
    # Test GPU memory
    print(f"   Current GPU: {torch.cuda.current_device()}")
    print(f"   GPU Memory - Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"   GPU Memory - Available: {torch.cuda.memory_reserved(0) / 1024**3:.1f} GB")
    
    # Simple tensor test on GPU
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.mm(x, y)
        print("✅ GPU tensor operations working correctly")
    except Exception as e:
        print(f"❌ GPU tensor operations failed: {e}")
        
else:
    print("❌ CUDA is not available!")
    print("   Possible reasons:")
    print("   - NVIDIA GPU driver not installed")
    print("   - PyTorch CPU-only version installed")
    print("   - CUDA toolkit version mismatch")

print()
print("=" * 60)
print("📁 DATASET VERIFICATION")
print("=" * 60)

# Test 4: Check dataset availability
import os
dataset_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
if os.path.exists(dataset_path):
    print("✅ Training dataset found!")
    subdirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    apple_classes = [d for d in subdirs if d.startswith('Apple')]
    print(f"   Total classes: {len(subdirs)}")
    print(f"   Apple classes: {len(apple_classes)}")
    print("   Apple disease classes:")
    for apple_class in apple_classes:
        class_path = os.path.join(dataset_path, apple_class)
        num_images = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        print(f"     - {apple_class}: {num_images} images")
else:
    print("❌ Training dataset not found!")
    print(f"   Expected path: {dataset_path}")

test_path = "archive/test/test"
if os.path.exists(test_path):
    print("✅ Test dataset found!")
    apple_test_images = [f for f in os.listdir(test_path) if f.lower().startswith('apple')]
    print(f"   Apple test images: {len(apple_test_images)}")
else:
    print("❌ Test dataset not found!")

print()
print("=" * 60)
print("🎯 ENVIRONMENT READY FOR PLANT DISEASE DETECTION!")
print("=" * 60)
