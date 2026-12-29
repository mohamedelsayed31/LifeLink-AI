@echo off
setlocal
cd /d "%~dp0"
set "AR_PY=python"
if exist "backend\.venv\Scripts\python.exe" set "AR_PY=%CD%\backend\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "AR_PY=%CD%\.venv\Scripts\python.exe"
"%AR_PY%" "backend\start_ar_api.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo AR API did not start. See the message above.
exit /b %RC%
