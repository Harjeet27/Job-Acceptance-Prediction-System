@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" python -m venv .venv
if not exist "%PY%" goto error
"%PY%" -c "import streamlit,plotly,pandas,sklearn,sqlalchemy,pymysql,psutil" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install -r requirements-lock.txt
  if errorlevel 1 goto error
)
if not exist HR_Job_Placement_Dataset.csv (
  echo Supply the authorized CSV as described in README.md.
  exit /b 1
)
if not exist results\importance.csv (
  "%PY%" train.py
  if errorlevel 1 goto error
)
"%PY%" launch.py %*
if errorlevel 1 goto error
exit /b 0
:error
echo Dashboard could not start. See the error above. Check README.md for Python prerequisites.
pause
exit /b 1
