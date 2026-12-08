@echo off
cd /d %~dp0
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Setup done. Open .env and put your OPENAI_API_KEY, then edit config.json with the stores.
pause
