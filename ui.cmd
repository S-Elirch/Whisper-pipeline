@echo off
rem Start from source: run ui\ui_server.py with the Python in this folder's .venv.
rem No .venv yet (fresh clone / unzip): if uv is installed, run "uv sync" once first.
rem Messages are ASCII on purpose: cmd.exe misreads non-ASCII text in .cmd files on some code pages.
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
rem uv's cache is usually on C:, the project may be on another drive: hardlinks fail there, so copy without the warning.
if not defined UV_LINK_MODE set "UV_LINK_MODE=copy"
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "UV=uv"
where uv >nul 2>nul
if not errorlevel 1 goto sync
set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not exist "%UV%" goto nouv
:sync
echo First run: installing the Python environment with uv (needs internet, about 1-2 minutes)...
"%UV%" sync
if errorlevel 1 goto syncfail
if not exist "%PY%" goto syncfail
:run
"%PY%" "%~dp0ui\ui_server.py" %*
if errorlevel 1 pause
exit /b
:nouv
echo The Python environment is not installed yet, and uv was not found.
echo Install uv first: https://docs.astral.sh/uv/getting-started/installation/
echo Then close this window and double-click ui.cmd again (the first run installs everything).
pause
exit /b 1
:syncfail
echo "uv sync" failed. See the messages above (common causes: no internet, special characters in the folder path).
pause
exit /b 1
