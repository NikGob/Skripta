@echo off
REM Skripta launcher (Windows).
REM Starts the built desktop app when present, otherwise the local backend.
REM All paths are relative to the repository that contains this script.

setlocal
set "ROOT=%~dp0.."
set "APP=%ROOT%\desktop_app\build\bin\Skripta.exe"

if exist "%APP%" (
    start "" "%APP%"
    exit /b 0
)

set "BACKEND=%ROOT%\desktop_app\backend\api_server.py"
if not exist "%BACKEND%" (
    echo Backend not found: %BACKEND%
    exit /b 1
)

if "%SKRIPTA_PORT%"=="" set "SKRIPTA_PORT=8795"

set "PY=python"
if not "%SKRIPTA_PYTHON%"=="" (
    set "PY=%SKRIPTA_PYTHON%"
) else if exist "%ROOT%\.venv\Scripts\python.exe" (
    set "PY=%ROOT%\.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul && set "PY=py -3.11"
)

echo Skripta backend: http://127.0.0.1:%SKRIPTA_PORT%
%PY% "%BACKEND%"
