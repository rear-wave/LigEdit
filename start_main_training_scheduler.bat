@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHASHSEED=0"
start "" /b "%USERPROFILE%\miniconda3\pythonw.exe" -m tools.main_training_scheduler
exit /b 0
