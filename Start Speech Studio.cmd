@echo off
setlocal
cd /d "%~dp0"
if not exist ".tts-env\Scripts\python.exe" (
  echo Creating the Speech Studio environment...
  py -3.11 -m venv .tts-env
  if errorlevel 1 goto fail
)
if not exist ".tts-env\studio-v1.ready" (
  echo Installing the speech engine...
  ".tts-env\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements-tts.txt
  if errorlevel 1 goto fail
  echo ready> ".tts-env\studio-v1.ready"
)
".tts-env\Scripts\python.exe" import_voice.py
if not errorlevel 1 if not exist ".f5-env\ready" call "Install F5.cmd" auto
".tts-env\Scripts\python.exe" speech.py
if errorlevel 1 goto fail
".tts-env\Scripts\python.exe" studio.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Speech Studio stopped. Check the message above. Python 3.11 x64 and its py launcher are required.
pause
exit /b 1
