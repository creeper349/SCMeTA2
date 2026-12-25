@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title SCMeTA Web GUI
set "SCMM_START_EXIT="
pushd "%~dp0"
if errorlevel 1 goto failed
if not exist "scMM\webapp.py" (
  echo [SCMeTA] ERROR: scMM\webapp.py is missing. Keep the complete project next to this launcher.
  goto failed
)
call :find_python
if not defined SCMM_PYTHON (
  echo [SCMeTA] The local environment is missing. Running setup...
  call "%~dp0setup_scmm.cmd" --no-pause
  if errorlevel 1 goto failed
  call :find_python
)
if not defined SCMM_PYTHON (
  echo [SCMeTA] ERROR: Python was not found in .scmm-env after setup.
  goto failed
)
set "SCMM_V12=1"
set "SCMETA_DENOISE=asm"
set "SCMM_SPECTRA_BACKEND=native"
echo [SCMeTA] Python: %SCMM_PYTHON%
"%SCMM_PYTHON%" -B "scripts\build_spectra.py" --check
set "SCMM_START_EXIT=%errorlevel%"
if not "%SCMM_START_EXIT%"=="0" goto failed
echo [SCMeTA] Web address: http://127.0.0.1:8501
echo [SCMeTA] Keep this window open. Press Ctrl+C to stop SCMeTA.
"%SCMM_PYTHON%" -m streamlit run "scMM\webapp.py" --server.address=127.0.0.1 --server.port=8501 --server.disconnectedSessionTTL=28800 --server.headless=false --browser.gatherUsageStats=false
set "SCMM_START_EXIT=%errorlevel%"
if not "%SCMM_START_EXIT%"=="0" goto failed
popd
exit /b 0

:find_python
set "SCMM_PYTHON="
if exist ".scmm-env\Scripts\python.exe" set "SCMM_PYTHON=%CD%\.scmm-env\Scripts\python.exe"
if exist ".scmm-env\python.exe" set "SCMM_PYTHON=%CD%\.scmm-env\python.exe"
exit /b 0

:failed
if not defined SCMM_START_EXIT set "SCMM_START_EXIT=1"
echo.
echo [SCMeTA] ERROR: Startup failed with exit code %SCMM_START_EXIT%.
echo [SCMeTA] Review the error above. Run setup_scmm.cmd to check or complete the environment.
echo [SCMeTA] The window stays open until you press a key.
pause
exit /b %SCMM_START_EXIT%
