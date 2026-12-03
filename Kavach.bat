@echo off
rem Double-click to start the Kavach desktop app (live call widget + dashboard).
cd /d "%~dp0"
start "" "%~dp0venv\Scripts\pythonw.exe" -m kavach.app
