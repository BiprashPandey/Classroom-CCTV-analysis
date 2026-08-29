@echo off
REM One-time setup for the Classroom Vision Analytics & Attendance System.
REM Creates a virtual environment, installs dependencies, and exports models.

setlocal
cd /d "%~dp0"

echo [1/3] Creating virtual environment...
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate.bat

echo [2/3] Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency install failed. Install onnxruntime-gpu by hand if you have CUDA:
    echo   pip install onnxruntime-gpu==1.18.0
    goto :end
)

echo [3/3] Initializing database and exporting models...
python cli.py health
python export_models.py

echo.
echo Setup complete. To run:
echo   API:   python run_api.py
echo   UI:    streamlit run ui/app.py   (or: python run_ui.py)
echo   CLI:   python cli.py --help

:end
endlocal
