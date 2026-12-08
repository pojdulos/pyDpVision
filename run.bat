@echo off
setlocal

if not exist .venv\Scripts\python.exe (
    echo Virtual environment not found. Run setup.bat first.
    exit /b 2
)

.venv\Scripts\python.exe main.py %*
