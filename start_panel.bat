@echo off
rem JEPA control panel launcher (ASCII only on purpose: cmd parses this file in the OEM codepage).
rem Double-click it. It asks for admin rights once (UAC), then starts tools\panel\server.py with
rem the project venv. Children started from the panel inherit admin rights, so F8/F9 work in game.
setlocal
cd /d "%~dp0"

net session >nul 2>&1
if errorlevel 1 goto :elevate

rem ---------------------------------------------------------------- elevated from here on
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title JEPA Control Panel
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found. Create the venv first, see docs.
    pause
    exit /b 1
)
set "NOBROWSER="
if /i "%~1"=="--from-user" set "NOBROWSER=--no-browser"
echo Starting control panel on http://127.0.0.1:8790 ...
echo Closing this window stops every process started from the panel.
".venv\Scripts\python.exe" tools\panel\server.py --port 8790 %NOBROWSER%
echo.
echo Panel stopped.
pause
exit /b 0

:elevate
rem Not admin: relaunch this .bat elevated, then open the browser from this (non-admin) side
rem so the browser itself does not run as administrator.
echo Requesting administrator rights (UAC)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath '%~f0' -ArgumentList '--from-user' -Verb RunAs -ErrorAction Stop } catch { Write-Host 'UAC was cancelled.'; exit 1 }"
if errorlevel 1 (
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i = 0; $i -lt 60; $i++) { try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', 8790); $c.Close(); Start-Process 'http://127.0.0.1:8790'; exit 0 } catch { Start-Sleep -Milliseconds 500 } }; Write-Host 'Panel did not start within 30 s, check the admin window.'; Start-Sleep 5"
exit /b 0
