@echo off
echo Activating plantgpu environment...
call %USERPROFILE%\anaconda3\Scripts\activate.bat plantgpu

echo Installing PyTorch with CUDA 12.1...
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

echo Installing image processing libraries...
conda install -c conda-forge opencv matplotlib scikit-image pillow -y

echo Installing additional libraries...
pip install pandas numpy seaborn jupyter notebook ipykernel

echo Setup completed!
pause
