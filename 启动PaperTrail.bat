@echo off
rem PaperTrail launcher: prefer "python" on PATH, fall back to the conda env.
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
    python run.py
) else (
    "C:\Users\DELL\.conda\envs\pytorch\python.exe" run.py
)
if errorlevel 1 pause
