@echo off
cd /d "%~dp0"
set "PY=..\..\LifeLink_MediaPipe_Test\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" identify.py
pause
