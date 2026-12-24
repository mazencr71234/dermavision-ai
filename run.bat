@echo off
rem Start DermaVision AI; bootstrap the project-local environment only on first run.
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"
set PYTHONUTF8=1

set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo First run: creating the project environment and installing dependencies...
  call "%ROOT%setup.bat"
  if errorlevel 1 (
    echo Setup failed. Review the installation message above.
    exit /b 1
  )
)

if not defined PORT set "PORT=8000"
if not defined DERMA_ENABLE_UNET set "DERMA_ENABLE_UNET=1"
"%PY%" -c "import socket,sys; s=socket.socket(); s.settimeout(.5); r=s.connect_ex(('127.0.0.1',int(sys.argv[1]))); s.close(); sys.exit(1 if r==0 else 0)" %PORT% >nul 2>nul
if errorlevel 1 (
  echo Port %PORT% is already in use.
  echo Close the other application or set another port, for example: set PORT=8001
  exit /b 1
)

echo Starting DermaVision AI at http://127.0.0.1:%PORT%
echo API documentation: http://127.0.0.1:%PORT%/docs
"%PY%" -m uvicorn src.api.main:app --host 127.0.0.1 --port %PORT%
if errorlevel 1 (
  echo.
  echo The server stopped with an error. Review the message above and verify dependencies.
)
endlocal
