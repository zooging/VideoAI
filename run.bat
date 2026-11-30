@echo off
cd /d C:\VideoAI
if not exist .venv\Scripts\python.exe (
  echo [ERROR] Virtual environment not found. Run setup first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python app.py
pause
