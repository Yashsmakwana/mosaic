@echo off
setlocal
set "PROJECT_ROOT=%~dp0..\.."
set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo Python executable not found at %PYTHON_EXE% 1>&2
    exit /b 1
)

"%PYTHON_EXE%" "%PROJECT_ROOT%\integrations\uci\mosaic_prime_uci.py" %*
endlocal
