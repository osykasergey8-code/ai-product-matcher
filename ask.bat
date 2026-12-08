@echo off
cd /d %~dp0
call .venv\Scripts\activate
set /p Q=Question: 
python -m apm ask "%Q%"
pause
