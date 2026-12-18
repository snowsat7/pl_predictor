@echo off
cd /d "%~dp0"
echo Starting dashboard from: %CD%
".venv\Scripts\python.exe" dashboard.py
pause
