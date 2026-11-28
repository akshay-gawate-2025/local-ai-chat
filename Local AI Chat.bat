@echo off
setlocal

set "APP_DIR=%~dp0"
set "PYTHONW=%APP_DIR%.venv\Scripts\pythonw.exe"
set "APP=%APP_DIR%local_chat_app.py"

if not exist "%PYTHONW%" (
    echo Project Python was not found:
    echo "%PYTHONW%"
    echo.
    echo Create the .venv environment and install requirements.txt first.
    pause
    exit /b 1
)

if not exist "%APP%" (
    echo App entry point was not found:
    echo "%APP%"
    pause
    exit /b 1
)

start "" /D "%APP_DIR%" "%PYTHONW%" "%APP%"
