@echo off
rem Starts the ancholik translator UI and opens it in your browser.
cd /d "%~dp0"
".venv\Scripts\python.exe" src\app.py %*
if errorlevel 1 pause
