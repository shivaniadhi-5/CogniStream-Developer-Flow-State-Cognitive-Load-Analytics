@echo off
start "CogniStream Backend" cmd /k "py -3.13 -m uvicorn backend:app --reload --port 8000"
timeout /t 3 /nobreak >nul
start "CogniStream Frontend" cmd /k "py -3.13 -m streamlit run app.py"