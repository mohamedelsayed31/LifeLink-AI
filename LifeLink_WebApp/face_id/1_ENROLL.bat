@echo off
cd /d "%~dp0"
set "PY=..\..\LifeLink_MediaPipe_Test\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set /p U=User ID to enroll (e.g. Patient_001 or Nurse_01): 
"%PY%" enroll.py --user %U%
pause
