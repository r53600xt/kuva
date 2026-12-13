@echo off
setlocal
cd /d "%~dp0"
title Kuva

rem ---- Already set up? Start, after installing anything an update added. ---
if not exist ".venv\kuva-installed.txt" goto setup
fc /b "pyproject.toml" ".venv\installed-pyproject.toml" >nul 2>nul
if not errorlevel 1 goto run
echo  Kuva was updated; installing what the new version needs...
".venv\Scripts\python.exe" -m pip install -e ".[clip]"
if errorlevel 1 goto failed
copy /y "pyproject.toml" ".venv\installed-pyproject.toml" >nul
goto run

:setup

echo.
echo  Setting up Kuva for the first time.
echo  This downloads about 3 GB and takes 5 to 15 minutes. Keep this window open.
echo.

rem ---- Find Python ---------------------------------------------------------
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY python --version >nul 2>nul && set "PY=python"
if not defined PY goto nopython

if exist ".venv\Scripts\python.exe" goto install
echo  Creating a private Python environment in the .venv folder...
%PY% -m venv .venv
if errorlevel 1 goto failed

:install
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto failed

echo.
echo  Installing PyTorch for NVIDIA graphics cards...
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo.
    echo  The graphics-card version of PyTorch could not be installed for this Python.
    echo  Installing the slower processor-only version instead. Kuva still works.
    "%VPY%" -m pip install torch
    if errorlevel 1 goto failed
)

echo.
echo  Installing Kuva...
"%VPY%" -m pip install -e ".[clip]"
if errorlevel 1 goto failed

"%VPY%" -c "import torch; print('  Graphics card in use:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (using the processor)')"
echo done> ".venv\kuva-installed.txt"
copy /y "pyproject.toml" ".venv\installed-pyproject.toml" >nul
echo.
echo  Setup finished.

:run
rem Always point the environment at the program files in this folder (takes a second).
".venv\Scripts\python.exe" -m pip install --no-deps -q -e . >nul 2>nul
echo.
echo  Starting Kuva. Your browser opens shortly; the very first start also
echo  downloads the image model (about 1.7 GB). Close this window to stop Kuva.
echo.
".venv\Scripts\python.exe" -m kuva serve
if errorlevel 1 goto failed
goto end

:nopython
echo  Python was not found. Install it from https://www.python.org/downloads/
echo  and tick "Add python.exe to PATH" on the first install screen. Then run this again.
goto end

:failed
echo.
echo  Something went wrong (see the messages above). Copy them and send them to Claude.
echo  Running start.bat again continues the setup where it stopped.

:end
echo.
pause
