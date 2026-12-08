@echo off
setlocal

if /I not "%~1"=="" if /I not "%~1"=="virtRTG" (
    echo Unknown plugin: %~1
    echo Usage: setup.bat [virtRTG]
    exit /b 2
)
if /I "%~1"=="virtRTG" if not exist plugins\virtRTG\pluginMain.py (
    echo virtRTG is not present in plugins\virtRTG.
    echo Clone the virtRTG repository there, then run setup.bat virtRTG again.
    exit /b 2
)
if /I "%~1"=="virtRTG" if not exist plugins\virtRTG\requirements.txt (
    echo virtRTG has no requirements.txt; install its dependencies from its repository instructions.
    exit /b 2
)

if not exist .venv\Scripts\python.exe (
    py -3 -m venv .venv
    if errorlevel 1 exit /b 1
)

.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 exit /b 1

.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

if /I "%~1"=="virtRTG" goto install_virtrtg
exit /b 0

:install_virtrtg
.venv\Scripts\python.exe -m pip install -r plugins\virtRTG\requirements.txt
if errorlevel 1 exit /b 1
exit /b 0
