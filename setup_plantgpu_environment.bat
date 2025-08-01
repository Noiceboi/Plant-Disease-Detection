@echo off
echo ===============================================
echo SETUP PLANT GPU ENVIRONMENT FOR DISEASE DETECTION
echo ===============================================
echo.

echo Step 1: Creating conda environment 'plantgpu' with Python 3.10...
conda create -n plantgpu python=3.10 -y

echo.
echo Step 2: Activating the environment...
call conda activate plantgpu

echo.
echo Step 3: Installing PyTorch with CUDA 12.1 support...
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

echo.
echo Step 4: Installing image processing libraries...
conda install -c conda-forge opencv matplotlib scikit-image pillow -y

echo.
echo Step 5: Installing additional useful libraries for plant disease detection...
pip install pandas numpy seaborn jupyter notebook ipykernel

echo.
echo ===============================================
echo SETUP COMPLETED! 
echo ===============================================
echo.
echo To activate this environment, run:
echo conda activate plantgpu
echo.
echo To test GPU availability, run Python and execute:
echo import torch
echo print("CUDA available:", torch.cuda.is_available())
echo print("CUDA version:", torch.version.cuda)
echo print("GPU:", torch.cuda.get_device_name(0))
echo.
pause
