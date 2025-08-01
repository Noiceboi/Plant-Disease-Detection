@echo off
echo Installing remaining libraries for plantgpu environment...
call %USERPROFILE%\anaconda3\Scripts\activate.bat plantgpu

echo.
echo Installing OpenCV...
conda install -c conda-forge opencv -y

echo.
echo Installing Matplotlib...
conda install -c conda-forge matplotlib -y

echo.
echo Installing scikit-image...
conda install -c conda-forge scikit-image -y

echo.
echo Installing Pillow...
conda install -c conda-forge pillow -y

echo.
echo Installing additional useful libraries...
pip install pandas numpy seaborn jupyter notebook ipykernel

echo.
echo ==============================================
echo SETUP COMPLETED SUCCESSFULLY!
echo ==============================================
echo.
echo Testing final installation...
python quick_test.py

echo.
pause
