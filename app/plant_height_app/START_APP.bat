@echo off
setlocal EnableExtensions
cd /d "%~dp0"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
rem The Python environment lives at a short path: pip fails with "filename too long" (WinError 206)
rem when it sits inside a deep folder, because PyTorch ships licence files eleven folders deep.
if defined LOCALAPPDATA (set "ENVDIR=%LOCALAPPDATA%\PlantHeight\venv") else (set "ENVDIR=%USERPROFILE%\PlantHeight\venv")
set "PYEXE=%ENVDIR%\Scripts\python.exe"
if exist "%PYEXE%" goto install

echo Creating the Python environment in %ENVDIR% (first start only)...
set "BASEPY="
python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 && set "BASEPY=python"
if not defined BASEPY py -3.12 -c "import sys" >nul 2>&1 && set "BASEPY=py -3.12"
if not defined BASEPY py -3.13 -c "import sys" >nul 2>&1 && set "BASEPY=py -3.13"
if not defined BASEPY py -3.11 -c "import sys" >nul 2>&1 && set "BASEPY=py -3.11"
if not defined BASEPY py -3.14 -c "import sys" >nul 2>&1 && set "BASEPY=py -3.14"
if not defined BASEPY (
  echo Python 3.11 to 3.14 was not found. Install 64-bit Python from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer, then start again.
  pause
  exit /b 1
)
echo Using %BASEPY%
%BASEPY% -m venv "%ENVDIR%"
if errorlevel 1 (
  echo Could not create the Python environment; see the message above.
  pause
  exit /b 1
)

:install
"%PYEXE%" -m pip install --upgrade pip >nul 2>&1
echo Installing components into %ENVDIR% (first start can take several minutes)...
"%PYEXE%" -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 (
  echo Installing the components failed; see the messages above.
  pause
  exit /b 1
)
echo Starting the app; your browser will open.
"%PYEXE%" -m streamlit run "%~dp0app.py"
if errorlevel 1 pause
