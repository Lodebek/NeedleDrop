@echo off
title NeedleDrop Launcher
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1
echo Ensuring Ollama is running for local DJ brain ...
start "Ollama" /min ollama serve >nul 2>&1
rem ACE-Step 1.5 (:8001) auto-starts on demand on the first AI Radio / RIFF request and auto-stops after idle timeout.
echo Starting NeedleDrop local backend on http://127.0.0.1:8787 ...
start "NeedleDrop Backend" /min ".venv\Scripts\python.exe" -m uvicorn server.app:app --host 127.0.0.1 --port 8787 --no-access-log
timeout /t 3 /nobreak >nul
echo Launching NeedleDrop Deck ...
start "NeedleDrop Deck" /min cmd /c "cd /d ""%~dp0desktop"" && npm start"
