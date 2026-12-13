@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "POSE_PYTHON=python"
if exist "E:\Software\Anaconda\python.exe" set "POSE_PYTHON=E:\Software\Anaconda\python.exe"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; if (!(Get-NetFirewallRule -Name LightPose-Windows-HTTPS-8443 -ErrorAction SilentlyContinue)) { $file=(Resolve-Path '.\Allow-LightPose.ps1').Path; $admin=Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File '+[char]34+$file+[char]34) -Wait -PassThru; exit $admin.ExitCode }"
if errorlevel 1 (
    echo Could not allow HTTPS on Wi-Fi. Approve the Windows firewall setup and retry.
    pause
    exit /b 1
)
"%POSE_PYTHON%" -u phone_https.py
if errorlevel 1 pause
