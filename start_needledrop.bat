@echo off
title NeedleDrop Launcher
cd /d "%~dp0"
echo Ensuring Ollama is running for local DJ brain ...
start "Ollama" /min ollama serve >nul 2>&1
if exist "upstream\ACE-Step-1.5\.venv\Scripts\python.exe" (
  echo Starting ACE-Step 1.5 AI radio sidecar on http://127.0.0.1:8001 ...
  start "ACE-Step 1.5" /min cmd /c "cd /d ""%~dp0upstream\ACE-Step-1.5"" && "".venv\Scripts\python.exe"" -m uvicorn acestep.api_server:app --host 127.0.0.1 --port 8001 --workers 1"
)
echo Starting NeedleDrop local backend on http://0.0.0.0:8787 ...
start "NeedleDrop Backend" /min ".venv\Scripts\python.exe" -m uvicorn server.app:app --host 0.0.0.0 --port 8787
timeout /t 3 /nobreak >nul
echo Launching NeedleDrop Deck ...
start "NeedleDrop Deck" /min cmd /c "cd /d ""%~dp0desktop"" && npm start"
