@echo off
setlocal
set "TRAIN_DATA=%USERPROFILE%\Desktop\train_data"
set "CORRECTION_DATA=%USERPROFILE%\Desktop\correct_data"
if not defined LIGEDIT_WEB_PORT set "LIGEDIT_WEB_PORT=8088"
if not exist "%TRAIN_DATA%" goto missing_train
if not exist "%CORRECTION_DATA%" mkdir "%CORRECTION_DATA%"
echo Building LigEdit Web container...
docker build -t ligedit-web .
if errorlevel 1 exit /b 1
docker rm -f ligedit-web >nul 2>nul
docker run -d --name ligedit-web --restart unless-stopped -p %LIGEDIT_WEB_PORT%:8000 -v "%TRAIN_DATA%:/data/train:ro" -v "%CORRECTION_DATA%:/data/correction" -e LIGEDIT_BASE_MODEL_PATH=/data/correction/.ligedit/main_model/current.onnx -e LIGEDIT_BASE_MODEL_METADATA_PATH=/data/correction/.ligedit/main_model/current.json -e LIGEDIT_AUTO_CORRECTION_TRAINING=1 ligedit-web
if errorlevel 1 exit /b 1
call "%~dp0install_training_tasks.bat"
if errorlevel 1 echo Warning: web service is running, but the 22:00 main-model task was not installed.
echo LigEdit Web is running at http://127.0.0.1:%LIGEDIT_WEB_PORT%
echo LAN clients: http://SERVER-LAN-IP:%LIGEDIT_WEB_PORT%
echo Logs: docker logs -f ligedit-web
exit /b 0
:missing_train
echo Training data directory not found: %TRAIN_DATA%
exit /b 1
