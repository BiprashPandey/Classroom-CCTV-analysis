@echo off
REM One-time setup for the Classroom Vision Analytics & Attendance System.
REM Creates a virtual environment (Python 3.11 via uv), installs dependencies,
REM and exports models.

setlocal
cd /d "%~dp0"

REM The pinned dependencies (onnxruntime-gpu==1.18.0, insightface, mediapipe,
REM decord, etc.) only ship wheels up to Python 3.12. This project targets
REM Python 3.10/3.11, so pin the interpreter explicitly instead of relying on
REM whatever is first on your PATH (which may be Python 3.13/3.14 and fail).

where uv >nul 2>nul
if errorlevel 1 (
    echo uv was not found. Install it from https://astral.sh/uv then re-run setup.bat
    goto :end
)

REM insightface==0.7.3 is sdist-only (no prebuilt Windows wheel), so it must be
REM compiled from source. That requires the Microsoft C++ Build Tools (MSVC).
REM Check for them up front so we fail fast with a clear message.

set "VSHOME="
where cl.exe >nul 2>nul && set "VSHOME=found"
if defined VSHOME goto :compiler_ok
if not exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" goto :compiler_ok
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSHOME=%%i"
:compiler_ok
if not defined VSHOME (
    echo.
    echo ERROR: Microsoft C++ Build Tools ^(MSVC^) were not found.
    echo insightface==0.7.3 ships only as source and needs a C++ compiler.
    echo.
    echo Install them, then re-run setup.bat:
    echo   1. Visit https://visualstudio.microsoft.com/visual-cpp-build-tools/
    echo   2. Download and run the "Build Tools" installer.
    echo   3. In the workload list, tick "Desktop development with C++".
    echo   4. Click Install, wait, then re-run setup.bat.
    echo.
    goto :end
)

set PYTHON_VERSION=3.11

echo [1/3] Creating virtual environment (Python %PYTHON_VERSION%)...
if not exist .venv (
    uv venv --python %PYTHON_VERSION% .venv
    if errorlevel 1 (
        echo Failed to create the virtual environment with Python %PYTHON_VERSION%.
        goto :end
    )
)

echo [2/3] Installing dependencies...
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 (
    echo Dependency install failed. Install onnxruntime-gpu by hand if you have CUDA:
    echo   .venv\Scripts\python.exe -m pip install onnxruntime-gpu==1.18.0
    goto :end
)

set "PY=.venv\Scripts\python.exe"

echo [3/3] Initializing database and exporting models...
%PY% cli.py health
%PY% export_models.py

echo.
echo Setup complete. To run:
echo   API:   python run_api.py
echo   UI:    streamlit run ui/app.py   (or: python run_ui.py)
echo   CLI:   python cli.py --help

:end
endlocal
