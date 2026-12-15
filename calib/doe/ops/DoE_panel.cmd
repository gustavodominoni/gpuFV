@echo off
rem DoE operator panel: copy this file to the Windows desktop and double-click it.
rem It starts the panel in Ubuntu and opens it in the browser (http://localhost:8650/).
title DoE panel - keep this window open while the runs go (minimised is fine)
wsl.exe -- bash -lc "python3 ~/gpuFV/calib/doe/ops/panel.py --open"
echo.
echo The panel has stopped. Press a key to close this window.
pause >nul
