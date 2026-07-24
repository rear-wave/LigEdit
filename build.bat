@echo off
chcp 65001 >nul
echo ============================================
echo   LigEdit - Build EXE (Windows)
echo ============================================
echo.

pip show PyInstaller >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing PyInstaller...
    pip install pyinstaller
)

echo Building LigEdit.exe ...
echo.

pyinstaller --clean --noconfirm LigEdit.spec

set BUILD_EXIT=%errorlevel%

echo.
if not %BUILD_EXIT% equ 0 goto build_failed
if not exist "dist\LigEdit.exe" goto build_failed
echo ============================================
echo   SUCCESS: dist\LigEdit.exe
echo ============================================
goto build_done

:build_failed
echo ============================================
echo   FAILED - check errors above
echo ============================================
exit /b 1

:build_done

pause
