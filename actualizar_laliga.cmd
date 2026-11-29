@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: No se encuentra el entorno virtual .venv
    exit /b 1
)
".venv\Scripts\python.exe" actualizar_laliga.py %*
exit /b %errorlevel%
