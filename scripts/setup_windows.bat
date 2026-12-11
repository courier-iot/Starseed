@echo off
rem Creates .venv and installs PyTorch with CUDA (falls back to CPU if no NVIDIA GPU).
cd /d "%~dp0.."

python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  echo NVIDIA GPU found, installing CUDA PyTorch
  pip install torch --index-url https://download.pytorch.org/whl/cu124 || goto :error
) else (
  echo No NVIDIA GPU found, installing CPU PyTorch
  pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :error
)
pip install -r requirements.txt pyarrow || goto :error
python -m starseed info
pause
exit /b 0

:error
echo Setup failed.
pause
exit /b 1
