@echo off
rem One-time Windows setup. Keeps the environment inside this project folder.
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"
set PYTHONUTF8=1

if not exist ".venv\Scripts\python.exe" (
  where python >nul 2>nul
  if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
      echo Python was not found. Install Python 3.10+ with the Python Launcher, then run setup.bat again.
      exit /b 1
    )
    py -3 -m venv .venv || (echo Could not create .venv. & exit /b 1)
  ) else (
    python -m venv .venv || (echo Could not create .venv. & exit /b 1)
  )
)

set "PY=%ROOT%.venv\Scripts\python.exe"
"%PY%" --version || exit /b 1
"%PY%" -m pip install --upgrade pip || exit /b 1

rem Install the CPU PyTorch build once; requirements below will reuse it.
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || (
  echo WARNING: CPU PyTorch installation failed. Review the error before continuing.
  exit /b 1
)

rem FAISS wheels may not be available for every Windows/Python combination.
rem Exclude FAISS from the base install, then try it separately. The app has an explicit NumPy fallback.
"%PY%" -c "from pathlib import Path; p=Path('requirements.txt'); lines=p.read_text(encoding='utf-8').splitlines(); Path('.venv-requirements.txt').write_text('\n'.join(x for x in lines if x.strip() and not x.strip().startswith(('torch','torchvision','faiss-cpu')))+'\n', encoding='utf-8')" || exit /b 1
"%PY%" -m pip install -r .venv-requirements.txt || (del .venv-requirements.txt >nul 2>nul & exit /b 1)
del .venv-requirements.txt >nul 2>nul
"%PY%" -m pip install faiss-cpu
if errorlevel 1 (
  echo WARNING: faiss-cpu is unavailable in this Windows/Python environment.
  echo The application can still run with its explicit NumPy retrieval backend.
  echo For a real FAISS index, use the supplied Google Colab RAG notebook or a supported Linux environment.
)

if not exist .env copy .env.example .env >nul
if not exist models mkdir models
if not exist "models\README.md" echo Place verified SVM and EfficientNet checkpoints here. U-Net is disabled by default.>"models\README.md"
echo.
echo Setup completed. Edit .env only if you need optional API credentials.
echo Start the application with run.bat
endlocal
