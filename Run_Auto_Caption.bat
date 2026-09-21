@echo off
echo ===================================================
echo   YouTube Shorts Auto-Caption Generator
echo ===================================================

if "%~1"=="" (
    echo [ERROR] Please drag and drop a video file onto this icon!
    pause
    exit /b
)

echo.
echo [START] Processing file: %~1
echo Generating captions... Please do not close this window!
echo.

set PYTHONIOENCODING=utf-8

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not added to PATH.
    pause
    exit /b
)

python "%~dp0auto_caption.py" "%~1" --font "Anton" --fontsdir "%~dp0fonts\Anton"

if errorlevel 1 (
    echo.
    echo [ERROR] An error occurred. Please check the text above.
    pause
    exit /b
)

echo.
echo ===================================================
echo [DONE] The '_captioned' video has been created!
echo ===================================================
pause