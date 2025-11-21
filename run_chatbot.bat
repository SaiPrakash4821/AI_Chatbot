@echo off
echo ===============================
echo   OFFLINE RAG CHATBOT LAUNCHER
echo ===============================
echo.

echo Activating virtual environment...
call venv\Scripts\activate

IF %ERRORLEVEL% NEQ 0 (
    echo ERROR: Virtual environment not found.
    echo Create it first with: python -m venv venv
    pause
    exit /b
)

echo Starting Ollama server...
start cmd /k "ollama serve"
timeout /t 3 > nul

echo Running Streamlit App...
start cmd /k "streamlit run app.py"

echo.
echo Your chatbot is now running at:
echo   http://localhost:8501
pause
