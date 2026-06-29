@echo off
set "SELF_DIR=%~dp0"
set "SELF_DIR=%SELF_DIR:~0,-1%"
pushd "%SELF_DIR%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SELF_DIR%\launcher_embed.ps1"
pause
