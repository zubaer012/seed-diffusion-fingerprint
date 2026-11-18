@echo off
rem Stops the experiments after killing the current step. Everything finished so far is kept;
rem START_RUN.bat continues where it stopped.
cd /d "%~dp0"
echo stop > logs\STOP
echo Stop requested. The progress window will show STOPPED within a few seconds.
pause
