@echo off
rem Double-click to open the Shorts Pipeline app.
rem Finds the virtual environment in <project>\.venv or one folder above (<project>\..\.venv).
setlocal
cd /d "%~dp0.."
set "PROJECT=%CD%"
set "VENV="
if exist "%PROJECT%\.venv\Scripts\python.exe" set "VENV=%PROJECT%\.venv"
if not defined VENV if exist "%PROJECT%\..\.venv\Scripts\python.exe" for %%I in ("%PROJECT%\..\.venv") do set "VENV=%%~fI"
if not defined VENV (
  echo Could not find the virtual environment ^(.venv^).
  echo Looked in:  %PROJECT%\.venv
  echo        and:  %PROJECT%\..\.venv
  echo Create it with:  python -m venv .venv   and then:  pip install -e ".[ml,app]"
  pause
  exit /b 1
)
call "%VENV%\Scripts\activate.bat"
python -c "import webview" >nul 2>&1
if errorlevel 1 (
  echo Installing the window component ^(pywebview^), one time only...
  python -m pip install "pywebview>=5"
  if errorlevel 1 ( echo Install failed. & pause & exit /b 1 )
)
python -m shorts_pipeline.app
if errorlevel 1 (
  echo.
  echo The app closed with an error ^(see above^).
  pause
)
endlocal
