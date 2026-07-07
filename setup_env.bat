@echo off
echo ===================================================
echo Setting up Tuberculosis Medical AI Environment
echo ===================================================

python -m venv .venv
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to create virtual environment.
    exit /b %ERRORLEVEL%
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies from requirements.txt...
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install dependencies.
    exit /b %ERRORLEVEL%
)

echo Setup completed successfully!
pause
