@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "BCI_ROOT=%~1"
if not defined BCI_ROOT set "BCI_ROOT=D:\ChatGPT\bci-course-practice"
for %%D in ("%BCI_ROOT%") do set "BCI_ROOT=%%~fD"
for %%D in ("%BCI_ROOT%") do set "BCI_DRIVE=%%~dD"
if /I "%BCI_DRIVE%"=="C:" goto invalid_drive
if not exist "%BCI_DRIVE%\" goto invalid_drive

set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PIP_CACHE_DIR=%BCI_ROOT%\pip-cache"
set "TEMP=%BCI_ROOT%\temp"
set "TMP=%TEMP%"
set "HF_HOME=%BCI_DRIVE%\ModelCache\huggingface"
set "HF_HUB_CACHE=%HF_HOME%\hub"
set "HF_ASSETS_CACHE=%HF_HOME%\assets"
set "HF_XET_CACHE=%HF_HOME%\xet"
set "TORCH_HOME=%BCI_DRIVE%\ModelCache\torch"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%TEMP%" goto failed
set "BCI_PY=%BCI_ROOT%\repro-venv\Scripts\python.exe"
if exist "%BCI_PY%" goto check_dependencies

where py >nul 2>nul
if errorlevel 1 goto use_python
py -3.13 -m venv "%BCI_ROOT%\repro-venv"
if not errorlevel 1 goto check_dependencies

:use_python
python -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 13))"
if errorlevel 1 goto python_missing
python -m venv "%BCI_ROOT%\repro-venv"
if errorlevel 1 goto failed

:check_dependencies
"%BCI_PY%" -c "import torch,scipy,sklearn,numpy,threadpoolctl"
if not errorlevel 1 goto start
echo Installing BrainDecode AI dependencies. This is required only on the first run.
"%BCI_PY%" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
if errorlevel 1 goto failed
"%BCI_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

:start
if /I "%~2"=="llm" goto start_llm
"%BCI_PY%" -m bci_tool.web --root "%BCI_ROOT%" --port 0 --open
if errorlevel 1 goto failed
exit /b 0

:start_llm
"%BCI_PY%" -m bci_tool.web --root "%BCI_ROOT%" --port 0 --open --local-llm
if errorlevel 1 goto failed
exit /b 0

:invalid_drive
echo Choose an existing non-C drive for the experiment directory.
goto failed

:python_missing
echo Install Python 3.13 for Windows, then start this launcher again.

:failed
echo BrainDecode AI could not start. Review the terminal output above.
pause
exit /b 1
