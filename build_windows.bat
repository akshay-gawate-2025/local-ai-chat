@echo off
setlocal

set "PROJECT_DIR=%~dp0"
set "PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Project Python was not found:
    echo "%PYTHON%"
    echo Create the .venv environment before building.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
"%PYTHON%" -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name "Local AI Chat" ^
    --icon "%PROJECT_DIR%app_logo_desktop.ico" ^
    --version-file "%PROJECT_DIR%version_info.txt" ^
    --add-data "%PROJECT_DIR%app_logo_desktop.ico;." ^
    --add-data "%PROJECT_DIR%app_logo.ico;." ^
    --add-data "%PROJECT_DIR%app_logo.png;." ^
    --add-data "%PROJECT_DIR%app_logo2.png;." ^
    --add-data "%PROJECT_DIR%app_logo.ico.png;." ^
    --add-data "%PROJECT_DIR%app_logo_small.png;." ^
    --add-data "%PROJECT_DIR%assets;assets" ^
    --collect-all google.antigravity ^
    --collect-all edge_tts ^
    --collect-all spellchecker ^
    --hidden-import pythoncom ^
    --hidden-import pywintypes ^
    --hidden-import win32com.client ^
    --distpath "%PROJECT_DIR%dist" ^
    --workpath "%PROJECT_DIR%build\pyinstaller" ^
    --specpath "%PROJECT_DIR%build" ^
    "%PROJECT_DIR%local_chat_app.py"

if errorlevel 1 (
    echo.
    echo Build failed. Review the errors above.
    pause
    exit /b 1
)

echo.
echo Build complete: "%PROJECT_DIR%dist\Local AI Chat.exe"
pause
