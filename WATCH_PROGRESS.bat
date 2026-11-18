@echo off
rem Live progress window. Closing it does NOT stop the experiments; double-click again to reopen.
cd /d "%~dp0"
title Seed-fingerprint experiments - live progress
mode con: cols=160 lines=60
".venv\Scripts\python.exe" scripts\monitor.py %*
pause
