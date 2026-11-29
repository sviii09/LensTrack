@echo off
cd /d "%~dp0"
set "PYTHON=C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if not exist "model\cataract_baseline.json" (
  "%PYTHON%" train_model.py
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
"%PYTHON%" app.py
pause
