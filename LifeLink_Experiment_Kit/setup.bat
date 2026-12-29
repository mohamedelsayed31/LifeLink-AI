@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || python -m venv .venv
)
.venv\Scripts\python -m pip install -r requirements.txt
echo.
echo Setup done.
pause
