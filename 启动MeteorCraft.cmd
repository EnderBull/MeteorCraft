@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto launch
echo MeteorCraft cannot find .venv\Scripts\python.exe. See README.md to set up the local environment. 1>&2
pause
exit /b 1

:launch
".venv\Scripts\python.exe" -B launch.py %*
set "exit_code=%errorlevel%"
if not "%exit_code%"=="0" pause
exit /b %exit_code%
