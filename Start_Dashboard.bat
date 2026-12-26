@echo off
REM [AI] ChatGPT-created local launcher. Run from the extracted project on Windows.
cd /d "%~dp0"
if not exist ".venv-dashboard\Scripts\python.exe" (
  py -3.12 -m venv .venv-dashboard
  if errorlevel 1 goto failed
  ".venv-dashboard\Scripts\python.exe" -m pip install -e ".[dashboard]"
  if errorlevel 1 goto failed
)
echo Starting the private P1 dashboard at http://127.0.0.1:8501
echo Open that address in your browser. Close this window to stop the server.
".venv-dashboard\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or startup failed. Install Python 3.12 and check the error above.
pause
exit /b 1
