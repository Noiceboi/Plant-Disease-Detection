#!/usr/bin/env python3
"""
Comprehensive Environment Test for Apple Disease Detection Project with EfficientNetB0
Kiểm tra toàn diện môi trường cho dự án phân loại bệnh lá táo với EfficientNetB0
"""

import sys
import os
print("=" * 80)
print("🔧 COMPREHENSIVE ENVIRONMENT TEST FOR PLANTGPU ENVIRONMENT")
print("🍎 Apple Disease Detection with EfficientNetB0")
print("=" * 80)

# Test 1: Python version and environment
print(f"🐍 Python version: {sys.version}")
print(f"📍 Python executable: {sys.executable}")

# Check if in plantgpu environment
if 'plantgpu' in sys.executable.lower():
    print("✅ Running in plantgpu environment")
else:
    print("❌ NOT running in plantgpu environment")
    print(f"   Current path: {sys.executable}")

print()

# Test 2: Core libraries
print("📦 TESTING CORE LIBRARIES:")
print("-" * 50)

# PyTorch
try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
    
    # Test CUDA
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # Test simple GPU operation
        try:
            x = torch.randn(100, 100).cuda()
            y = torch.randn(100, 100).cuda() 
            z = torch.mm(x, y)
            print("✅ GPU tensor operations working")
        except Exception as e:
            print(f"❌ GPU operations failed: {e}")
    else:
        print("❌ CUDA not available")
        
except ImportError as e:
    print(f"❌ PyTorch: {e}")
    sys.exit(1)

# TorchVision
try:
    import torchvision
    print(f"✅ TorchVision: {torchvision.__version__}")
    
    # Test EfficientNet model loading
    try:
        from torchvision import models
        model = models.efficientnet_b0(pretrained=False)
        print("✅ EfficientNetB0 model loading works")
    except Exception as e:
        print(f"❌ EfficientNet loading failed: {e}")
        
except ImportError as e:
    print(f"❌ TorchVision: {e}")

# NumPy
try:
    import numpy as np
    print(f"✅ NumPy: {np.__version__}")
except ImportError as e:
    print(f"❌ NumPy: {e}")

# PIL
try:
    from PIL import Image
    print(f"✅ PIL (Pillow): {Image.__version__}")
    
    # Test image operations
    try:
        test_img = Image.new('RGB', (224, 224), (255, 0, 0))
        print("✅ PIL image operations working")
    except Exception as e:
        print(f"❌ PIL operations failed: {e}")
        
except ImportError as e:
    print(f"❌ PIL: {e}")

print()
print("🎨 TESTING VISUALIZATION LIBRARIES:")
print("-" * 50)

# Matplotlib
try:
    import matplotlib
    import matplotlib.pyplot as plt
    print(f"✅ Matplotlib: {matplotlib.__version__}")
    
    # Test plot creation
    try:
        matplotlib.use('Agg')  # Non-interactive backend
        fig, ax = plt.subplots(1, 1, figsize=(5, 3))
        ax.plot([1, 2, 3], [1, 4, 2])
        plt.close(fig)
        print("✅ Matplotlib plotting works")
    except Exception as e:
        print(f"❌ Matplotlib plotting failed: {e}")
        
except ImportError as e:
    print(f"❌ Matplotlib: {e}")

# Seaborn
try:
    import seaborn as sns
    print(f"✅ Seaborn: {sns.__version__}")
except ImportError as e:
    print(f"❌ Seaborn: {e}")

print()
print("🧠 TESTING MACHINE LEARNING LIBRARIES:")
print("-" * 50)

# Scikit-learn
try:
    import sklearn
    print(f"✅ Scikit-learn: {sklearn.__version__}")
    
    # Test classification metrics
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        print("✅ Classification metrics available")
    except ImportError as e:
        print(f"❌ Classification metrics: {e}")
        
except ImportError as e:
    print(f"❌ Scikit-learn: {e}")

# OpenCV
try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
    
    # Test image operations
    try:
        import numpy as np
        test_arr = np.zeros((224, 224, 3), dtype=np.uint8)
        # Simple operation to test OpenCV
        gray = cv2.cvtColor(test_arr, cv2.COLOR_BGR2GRAY)
        print("✅ OpenCV operations working")
    except Exception as e:
        print(f"❌ OpenCV operations failed: {e}")
        
except ImportError as e:
    print(f"❌ OpenCV: {e}")

print()
print("📊 TESTING DATA SCIENCE LIBRARIES:")
print("-" * 50)

# Pandas
try:
    import pandas as pd
    print(f"✅ Pandas: {pd.__version__}")
    
    # Test basic DataFrame operations
    try:
        test_df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
        print("✅ Pandas DataFrame operations working")
    except Exception as e:
        print(f"❌ Pandas operations failed: {e}")
        
except ImportError as e:
    print(f"❌ Pandas: {e}")

# Jupyter ecosystem
print("\n🎯 TESTING JUPYTER ECOSYSTEM:")
print("-" * 50)

# IPython
try:
    import IPython
    print(f"✅ IPython: {IPython.__version__}")
except ImportError as e:
    print(f"❌ IPython: {e}")

# Jupyter notebook
try:
    import notebook
    print(f"✅ Jupyter Notebook: {notebook.__version__}")
except ImportError as e:
    print(f"❌ Jupyter Notebook: {e}")

# IPykernel
try:
    import ipykernel
    print(f"✅ IPykernel: {ipykernel.__version__}")
except ImportError as e:
    print(f"❌ IPykernel: {e}")

print()
print("🔬 TESTING EFFICIENTNETB0 SPECIFIC REQUIREMENTS:")
print("-" * 50)

# Test EfficientNetB0 model loading specifically
try:
    import torch
    import torchvision.models as models
    
    # Test EfficientNetB0 creation
    model = models.efficientnet_b0(pretrained=False)
    print("✅ EfficientNetB0 model creation works")
    
    # Test model with dummy input
    if torch.cuda.is_available():
        device = torch.device('cuda')
        model = model.to(device)
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"✅ EfficientNetB0 GPU inference works: output shape {output.shape}")
    else:
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"✅ EfficientNetB0 CPU inference works: output shape {output.shape}")
        
except Exception as e:
    print(f"❌ EfficientNetB0 test failed: {e}")

# Test image preprocessing pipeline
try:
    import torchvision.transforms as transforms
    from PIL import Image
    
    # Create standard EfficientNetB0 transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Test with dummy image
    test_img = Image.new('RGB', (300, 300), (128, 128, 128))
    transformed = transform(test_img)
    print(f"✅ EfficientNetB0 preprocessing pipeline works: {transformed.shape}")
    
except Exception as e:
    print(f"❌ Image preprocessing pipeline failed: {e}")

print()
print("📊 TESTING DATA PROCESSING:")
print("-" * 50)

# Test transforms
try:
    import torchvision.transforms as transforms
    
    # Create test transform pipeline
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Test with PIL image
    from PIL import Image
    test_img = Image.new('RGB', (256, 256), (128, 128, 128))
    transformed = transform(test_img)
    print(f"✅ Transform pipeline works: {transformed.shape}")
    
except Exception as e:
    print(f"❌ Transform pipeline failed: {e}")

# Test DataLoader
try:
    from torch.utils.data import Dataset, DataLoader
    
    class DummyDataset(Dataset):
        def __len__(self):
            return 10
        def __getitem__(self, idx):
            return torch.randn(3, 224, 224), torch.randint(0, 4, (1,)).item()
    
    dataset = DummyDataset()
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
    
    # Test one batch
    for batch in loader:
        images, labels = batch
        print(f"✅ DataLoader works: batch shape {images.shape}")
        break
        
except Exception as e:
    print(f"❌ DataLoader failed: {e}")

print()
print("📁 TESTING DATASET ACCESS:")
print("-" * 50)

# Test dataset paths
train_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
val_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/valid"

apple_classes = [
    'Apple___healthy',
    'Apple___Apple_scab', 
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust'
]

if os.path.exists(train_path):
    print("✅ Training dataset path exists")
    
    # Check each class
    for apple_class in apple_classes:
        class_path = os.path.join(train_path, apple_class)
        if os.path.exists(class_path):
            jpg_files = [f for f in os.listdir(class_path) if f.lower().endswith('.jpg')]
            print(f"   {apple_class}: {len(jpg_files)} JPG files")
        else:
            print(f"❌ {apple_class} not found")
else:
    print("❌ Training dataset path not found")

if os.path.exists(val_path):
    print("✅ Validation dataset path exists")
else:
    print("❌ Validation dataset path not found")

print()
print("🚀 FINAL PLANTGPU ENVIRONMENT READINESS CHECK:")
print("-" * 50)

requirements_met = True
environment_correct = False

# Check if in plantgpu environment
if 'plantgpu' in sys.executable.lower():
    print("✅ Running in plantgpu environment")
    environment_correct = True
else:
    print("❌ NOT running in plantgpu environment")
    print(f"   Current executable: {sys.executable}")
    requirements_met = False

# Check critical requirements for EfficientNetB0
critical_libs = [
    ('torch', 'PyTorch'),
    ('torchvision', 'TorchVision'), 
    ('PIL', 'Pillow'),
    ('numpy', 'NumPy'),
    ('matplotlib', 'Matplotlib'),
    ('pandas', 'Pandas')
]

print("\n📋 CRITICAL LIBRARIES:")
for lib, name in critical_libs:
    try:
        __import__(lib)
        print(f"✅ {name}")
    except ImportError:
        print(f"❌ {name} - CRITICAL MISSING")
        requirements_met = False

# Optional but recommended libraries
optional_libs = [
    ('sklearn', 'Scikit-learn'),
    ('seaborn', 'Seaborn'),
    ('cv2', 'OpenCV'),
    ('IPython', 'IPython'),
    ('notebook', 'Jupyter Notebook'),
    ('ipykernel', 'IPykernel')
]

print("\n📋 OPTIONAL LIBRARIES:")
for lib, name in optional_libs:
    try:
        __import__(lib)
        print(f"✅ {name}")
    except ImportError:
        print(f"⚠️  {name} - Recommended")

# GPU check
print("\n🎮 GPU ACCELERATION:")
try:
    import torch
    if torch.cuda.is_available():
        print("✅ GPU acceleration available")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
    else:
        print("⚠️  No GPU - will use CPU (slower)")
except ImportError:
    print("❌ Cannot check GPU - PyTorch missing")

# Dataset check
print("\n📁 DATASET ACCESS:")
train_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
val_path = "archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/valid"

if os.path.exists(train_path) and os.path.exists(val_path):
    print("✅ Dataset paths accessible")
    
    # Check Apple classes specifically
    apple_classes = [
        'Apple___healthy',
        'Apple___Apple_scab', 
        'Apple___Black_rot',
        'Apple___Cedar_apple_rust'
    ]
    
    print("   Apple disease classes:")
    all_classes_found = True
    for apple_class in apple_classes:
        class_path = os.path.join(train_path, apple_class)
        if os.path.exists(class_path):
            jpg_files = [f for f in os.listdir(class_path) if f.lower().endswith('.jpg')]
            print(f"   ✅ {apple_class}: {len(jpg_files)} images")
        else:
            print(f"   ❌ {apple_class}: Not found")
            all_classes_found = False
    
    if not all_classes_found:
        requirements_met = False
else:
    print("❌ Dataset paths not found")
    requirements_met = False

print()
print("=" * 80)
if requirements_met and environment_correct:
    print("🎉 PLANTGPU ENVIRONMENT READY FOR EFFICIENTNETB0!")
    print("✅ All critical requirements met")
    print("✅ Correct environment active")
    print("🚀 You can now run: python apple_disease_efficientnet.py")
    print()
    print("💡 To activate this environment in future sessions:")
    print("   C:\\Users\\Admin\\anaconda3\\Scripts\\activate.bat C:\\Users\\Admin\\anaconda3\\envs\\plantgpu")
elif not environment_correct:
    print("❌ WRONG ENVIRONMENT!")
    print("⚠️  Please activate plantgpu environment:")
    print("   C:\\Users\\Admin\\anaconda3\\Scripts\\activate.bat C:\\Users\\Admin\\anaconda3\\envs\\plantgpu")
else:
    print("❌ PLANTGPU ENVIRONMENT NOT READY")
    print("⚠️  Please install missing critical libraries")
print("=" * 80)
