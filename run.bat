@echo off
REM ============================================================================
REM Launcher Otomatis Sistem Monitoring APD (YOLOv8 + OpenCV)
REM ============================================================================
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_monitoring.ps1" %*

