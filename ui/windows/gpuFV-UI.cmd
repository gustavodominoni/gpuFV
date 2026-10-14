@echo off
rem Starts the gpuFV UI inside WSL (in a minimised window; close it to stop
rem the UI) and opens it in the default browser. Copy this file anywhere,
rem e.g. to the desktop.
start "gpuFV UI" /min wsl.exe -d Ubuntu-26.04 -- bash -lc "bash ~/gpuFV/ui/run_ui.sh"
timeout /t 5 /nobreak >nul
start "" http://localhost:8765
