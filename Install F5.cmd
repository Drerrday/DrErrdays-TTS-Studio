@echo off
setlocal
cd /d "%~dp0"
echo Installing optional NVIDIA F5 speech support. Downloads several GB.
if not exist ".f5-env\Scripts\python.exe" py -3.11 -m venv .f5-env
set "PY=.f5-env\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto fail
"%PY%" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126 || goto fail
"%PY%" -m pip install f5-tts==1.2.0 "transformers>=4.48,<5" "torchcodec==0.7.0" || goto fail
"%PY%" -I -c "import torch; from f5_tts.api import F5TTS; print(torch.cuda.get_device_name(0))" || goto fail
echo ready> ".f5-env\ready"
if "%~1"=="auto" exit /b 0
echo Ready. Open Start Speech Studio.cmd and select Male then JARVIS.
pause
exit /b 0
:fail
echo F5 setup failed. Check the error above.
pause
exit /b 1
