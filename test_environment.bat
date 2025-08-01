@echo off
echo Checking plantgpu environment...
call %USERPROFILE%\anaconda3\Scripts\activate.bat plantgpu
echo.
echo Environment activated. Testing PyTorch...
python quick_test.py
echo.
echo Test completed.
pause
