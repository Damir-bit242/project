@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py") || (set "PY=python")
if not exist .venv\ready.txt (
  echo Первый запуск: устанавливаю библиотеки, нужен интернет...
  %PY% -m venv .venv || goto err
  .venv\Scripts\python -m pip install -r requirements.txt || goto err
  echo ok> .venv\ready.txt
)
.venv\Scripts\python -m streamlit run app.py
pause
exit /b
:err
echo Не получилось. Проверьте, что установлен Python 3.11 или новее и есть интернет.
pause
