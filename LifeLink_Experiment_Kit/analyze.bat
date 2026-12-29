@echo off
cd /d "%~dp0"
.venv\Scripts\python analyze.py
if exist results\Results_Report.html start "" results\Results_Report.html
pause
