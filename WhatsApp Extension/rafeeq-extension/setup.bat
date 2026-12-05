@echo off
echo Downloading MediaPipe files (one time)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\download-mediapipe.ps1"
echo.
pause
