#!/usr/bin/env python3
"""
CUDA and PlantGPU Environment Detection Script
Kiểm tra chi tiết môi trường CUDA và PlantGPU cho Apple Disease Detection
"""

import sys
import os
import subprocess
import platform

print("=" * 80)
print("🔍 PLANTGPU ENVIRONMENT & CUDA DETECTION")
print("🍎 Apple Disease Detection with EfficientNetB0")
print("=" * 80)

print("🖥️ SYSTEM INFORMATION:")
print("-" * 50)
print(f"OS: {platform.system()} {platform.release()}")
print(f"Architecture: {platform.architecture()[0]}")
print(f"Machine: {platform.machine()}")
print(f"Processor: {platform.processor()}")

# Check if running in plantgpu environment
if 'plantgpu' in sys.executable.lower():
    print("✅ Running in PlantGPU environment")
    print(f"   Environment path: {sys.executable}")
else:
    print("❌ NOT running in PlantGPU environment")
    print(f"   Current path: {sys.executable}")
    print("   ⚠️  Please activate: C:\\Users\\Admin\\anaconda3\\Scripts\\activate.bat C:\\Users\\Admin\\anaconda3\\envs\\plantgpu")

print()
print("🐍 PYTHON ENVIRONMENT:")
print("-" * 50)
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")

# Check for correct Python version (should be 3.10 in plantgpu)
version_info = sys.version_info
if version_info.major == 3 and version_info.minor == 10:
    print("✅ Correct Python version (3.10) for PlantGPU environment")
else:
    print(f"⚠️  Python version {version_info.major}.{version_info.minor} - Expected 3.10 for PlantGPU")

print()
print("🎯 CUDA DETECTION:")
print("-" * 50)

# Method 1: Check CUDA_PATH environment variable
cuda_path = os.environ.get('CUDA_PATH')
if cuda_path:
    print(f"✅ CUDA_PATH environment variable: {cuda_path}")
else:
    print("❌ CUDA_PATH environment variable not set")

# Method 2: Check PATH for CUDA
path_env = os.environ.get('PATH', '')
cuda_in_path = any('cuda' in p.lower() for p in path_env.split(os.pathsep))
if cuda_in_path:
    print("✅ CUDA found in PATH")
    cuda_paths = [p for p in path_env.split(os.pathsep) if 'cuda' in p.lower()]
    for cuda_path in cuda_paths[:3]:  # Show first 3
        print(f"   {cuda_path}")
else:
    print("❌ CUDA not found in PATH")

# Method 3: Try to run nvidia-smi
try:
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
    if result.returncode == 0:
        print("✅ nvidia-smi command available")
        # Extract CUDA version from nvidia-smi output
        lines = result.stdout.split('\n')
        for line in lines:
            if 'CUDA Version:' in line:
                cuda_version = line.split('CUDA Version:')[1].strip()
                print(f"   System CUDA Version: {cuda_version}")
                break
    else:
        print("❌ nvidia-smi command failed")
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    print("❌ nvidia-smi command not found")

# Method 4: Try to run nvcc
try:
    result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True, timeout=10)
    if result.returncode == 0:
        print("✅ nvcc compiler available")
        # Extract version from nvcc output
        for line in result.stdout.split('\n'):
            if 'release' in line.lower():
                print(f"   {line.strip()}")
                break
    else:
        print("❌ nvcc compiler failed")
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    print("❌ nvcc compiler not found")

print()
print("🔥 PYTORCH CUDA DETECTION:")
print("-" * 50)

try:
    import torch
    print(f"✅ PyTorch version: {torch.__version__}")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print("✅ PyTorch CUDA is available")
        print(f"   CUDA version (PyTorch): {torch.version.cuda}")
        print(f"   Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"   GPU {i}: {props.name}")
            print(f"   - Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"   - Compute Capability: {props.major}.{props.minor}")
            
        # Test GPU operation
        try:
            device = torch.device('cuda:0')
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            z = torch.mm(x, y)
            print("✅ GPU tensor operations successful")
        except Exception as e:
            print(f"❌ GPU operations failed: {e}")
    else:
        print("❌ PyTorch CUDA not available")
        print("   Possible reasons:")
        print("   - CUDA not installed")
        print("   - PyTorch CPU-only version")
        print("   - CUDA version mismatch")
        
except ImportError:
    print("❌ PyTorch not installed")

print()
print("🔧 ENVIRONMENT VARIABLES:")
print("-" * 50)

important_vars = [
    'CUDA_PATH', 'CUDA_HOME', 'CUDA_ROOT',
    'PYTHONPATH', 'CONDA_DEFAULT_ENV', 'CONDA_PREFIX'
]

for var in important_vars:
    value = os.environ.get(var)
    if value:
        print(f"✅ {var}: {value}")
    else:
        print(f"❌ {var}: Not set")

print()
print("📊 CONDA ENVIRONMENT INFO:")
print("-" * 50)

# Try to get conda environment info
try:
    result = subprocess.run(['conda', 'info'], capture_output=True, text=True, timeout=15)
    if result.returncode == 0:
        print("✅ Conda info retrieved:")
        lines = result.stdout.split('\n')
        for line in lines:
            if any(keyword in line.lower() for keyword in ['active environment', 'conda version', 'platform']):
                print(f"   {line.strip()}")
    else:
        print("❌ Could not retrieve conda info")
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    print("❌ Conda info command failed")

# Try to list conda environments
try:
    result = subprocess.run(['conda', 'env', 'list'], capture_output=True, text=True, timeout=15)
    if result.returncode == 0:
        print("\n✅ Available conda environments:")
        lines = result.stdout.split('\n')
        for line in lines:
            if line.strip() and not line.startswith('#'):
                print(f"   {line.strip()}")
    else:
        print("❌ Could not list conda environments")
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    print("❌ Conda env list command failed")

print()
print("=" * 80)
print("🏁 PLANTGPU ENVIRONMENT SUMMARY:")
print("=" * 80)

# Summary
summary = []

# Check if in plantgpu environment
if 'plantgpu' in sys.executable.lower():
    summary.append("✅ Running in PlantGPU environment")
    
    # Check Python version
    version_info = sys.version_info
    if version_info.major == 3 and version_info.minor == 10:
        summary.append("✅ Correct Python version (3.10)")
    else:
        summary.append(f"⚠️  Python version {version_info.major}.{version_info.minor} - Expected 3.10")
else:
    summary.append("❌ NOT running in PlantGPU environment")

# Check CUDA availability
try:
    import torch
    if torch.cuda.is_available():
        cuda_version = torch.version.cuda
        summary.append(f"✅ CUDA {cuda_version} available through PyTorch")
        
        # Check specific GPU
        if torch.cuda.device_count() > 0:
            gpu_name = torch.cuda.get_device_name(0)
            if 'RTX 4070 SUPER' in gpu_name:
                summary.append("✅ RTX 4070 SUPER detected - Perfect for training!")
            else:
                summary.append(f"✅ GPU detected: {gpu_name}")
    else:
        summary.append("❌ CUDA not available through PyTorch")
except ImportError:
    summary.append("❌ PyTorch not available")

# Check if system CUDA exists
if os.environ.get('CUDA_PATH') or any('cuda' in p.lower() for p in os.environ.get('PATH', '').split(os.pathsep)):
    summary.append("✅ System CUDA installation detected")
else:
    summary.append("❌ No system CUDA installation detected")

for item in summary:
    print(item)

print()
print("🎯 RECOMMENDATIONS FOR PLANTGPU:")
print("-" * 50)

# Provide specific recommendations
if 'plantgpu' not in sys.executable.lower():
    print("1. 🔄 ACTIVATE PlantGPU environment:")
    print("   C:\\Users\\Admin\\anaconda3\\Scripts\\activate.bat C:\\Users\\Admin\\anaconda3\\envs\\plantgpu")
    print()

try:
    import torch
    if not torch.cuda.is_available():
        print("2. 🔄 PyTorch CUDA might need reinstalling:")
        print("   conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y")
        print()
except ImportError:
    print("2. 🔄 Install PyTorch with CUDA in PlantGPU environment:")
    print("   conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y")
    print()

print("3. ✅ Next steps:")
print("   - Run: python quick_test.py (to verify all libraries)")
print("   - Run: python apple_disease_efficientnet.py (to start training)")

print()
print("💡 PLANTGPU ACTIVATION COMMAND:")
print("   C:\\Users\\Admin\\anaconda3\\Scripts\\activate.bat C:\\Users\\Admin\\anaconda3\\envs\\plantgpu")
print("=" * 80)
