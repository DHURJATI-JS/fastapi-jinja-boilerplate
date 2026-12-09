@echo off
rem Start the development server (http://127.0.0.1:8000). Extra args go to manage.py run.
rem   run.bat                  HOST and PORT from .env, auto-reload in development
rem   run.bat --port 8080      any manage.py run option: --host, --port, --workers, --no-reload
rem Needs the .venv created by install.bat. Stop the server with Ctrl+C.
rem Set NOPAUSE=1 to skip the pauses shown when .venv is missing or the server fails to start.

rem Keep variables local to this script and work from the project folder, the folder of this
rem file, even when it was started from another drive.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo .venv not found - run install.bat first.
  if not defined NOPAUSE pause
  exit /b 1
)
".venv\Scripts\python.exe" manage.py run %*
set "EXITCODE=%ERRORLEVEL%"
rem A failed start (port in use, invalid .env, ...) would close a double-clicked window before
rem the error message can be read: pause first.
if not "%EXITCODE%"=="0" if not defined NOPAUSE pause
exit /b %EXITCODE%
