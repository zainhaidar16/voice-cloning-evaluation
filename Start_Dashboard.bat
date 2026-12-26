@echo off
REM [AI] ChatGPT-created local launcher. Run from the extracted project on Windows.
cd /d "%~dp0"
if not exist ".venv-dashboard\Scripts\python.exe" (
  py -3.12 -m venv .venv-dashboard
  if errorlevel 1 goto failed
  if errorlevel 1 goto failed
)
".venv-dashboard\Scripts\python.exe" -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ['streamlit','qwen_tts','torch','transformers','pyarrow','huggingface_hub']) else 1)"
if errorlevel 1 (
  ".venv-dashboard\Scripts\python.exe" -m pip install -e ".[dashboard,qwen,evaluation]" pyarrow huggingface_hub
  if errorlevel 1 goto failed
)
set P1_LOCAL_TESTING=1
echo Starting the private P1 dashboard at http://127.0.0.1:8501
echo Open that address in your browser. Close this window to stop the server.
".venv-dashboard\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or startup failed. Install Python 3.12 and check the error above.
pause
exit /b 1
