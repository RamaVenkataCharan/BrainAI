@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=2"
set "EEG_PY=%CD%\.venv\Scripts\python.exe"
if exist "%EEG_PY%" goto run
if exist "%CD%\..\work\env\Scripts\python.exe" (
  set "EEG_PY=%CD%\..\work\env\Scripts\python.exe"
  goto run
)
echo Preparing a local Python environment. First setup may require internet access.
where uv >nul 2>nul
if errorlevel 1 goto standard
uv venv --python 3.12 .venv
if errorlevel 1 goto failed
uv pip install --python "%EEG_PY%" -r backend\requirements.txt
if errorlevel 1 goto failed
goto run
:standard
py -3.12 -m venv .venv
if errorlevel 1 python -m venv .venv
if errorlevel 1 goto failed
"%EEG_PY%" -m pip install -r backend\requirements.txt
if errorlevel 1 goto failed
:run
cd backend
"%EEG_PY%" launch.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start. Check README.md or open Neural-Link-3D.html for the offline example.
if /i not "%~1"=="--check" pause
exit /b 1
