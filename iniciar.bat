@echo off
rem Doble clic para iniciar. Antes abre MetaTrader 5 con tu cuenta conectada.
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Falta Python. Instala Python 3.12 desde python.org y vuelve a intentarlo.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Preparando por primera vez. Puede tardar varios minutos...
  py -3.12 -m venv .venv || py -3 -m venv .venv
)
.venv\Scripts\python.exe -m pip install -q -r requirements.txt
if errorlevel 1 (
  echo No se pudieron instalar las librerias.
  pause
  exit /b 1
)
.venv\Scripts\python.exe indicador_lstm.py --mt5 ORO NASDAQ --intervalo 15m
pause
