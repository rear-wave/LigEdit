@echo off
setlocal
if not defined LIGEDIT_TRAIN_DATA_DIR set "LIGEDIT_TRAIN_DATA_DIR=%USERPROFILE%\Desktop\train_data"
if not defined LIGEDIT_CORRECTION_DATA_DIR set "LIGEDIT_CORRECTION_DATA_DIR=%USERPROFILE%\Desktop\correct_data"
if not defined LIGEDIT_FEEDBACK_DIR set "LIGEDIT_FEEDBACK_DIR=%LIGEDIT_CORRECTION_DATA_DIR%\.ligedit"
if not defined LIGEDIT_EXPORT_DIR set "LIGEDIT_EXPORT_DIR=%LIGEDIT_CORRECTION_DATA_DIR%\exports"
if not defined LIGEDIT_HOST set "LIGEDIT_HOST=0.0.0.0"
if not defined LIGEDIT_PORT set "LIGEDIT_PORT=8088"
echo LigEdit Web is starting at http://127.0.0.1:%LIGEDIT_PORT%
echo LAN clients: http://SERVER-LAN-IP:%LIGEDIT_PORT%
python -m uvicorn webapp.app:app --host %LIGEDIT_HOST% --port %LIGEDIT_PORT% --workers 1
