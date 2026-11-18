@echo off
rem Starts (or resumes) the experiments as a background process that survives closing any window.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_detached.ps1 %*
start "" WATCH_PROGRESS.bat
