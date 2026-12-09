@echo off
rem One-click installer for Windows: double-click this file.
rem Options are passed through, e.g.:  install.bat -NoML -Dev -Yes
rem The work is done by scripts\install.ps1: its header lists the steps and the options
rem -NoDocker -NoML -Dev -Start -Yes -Python X.Y. Safe to run again: .env and the data are kept.
rem Set NOPAUSE=1 to skip the final pause, e.g. when another script or CI calls this file.

rem Keep variables local to this script and work from the project folder, the folder of this
rem file, even when it was started from another drive.
setlocal
cd /d "%~dp0"
rem Run the real installer. -ExecutionPolicy Bypass applies to this one PowerShell process only,
rem because the default execution policy usually blocks .ps1 scripts. -NoProfile skips the
rem user's PowerShell profile scripts.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
rem Save the exit code before the next commands overwrite it.
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
  echo.
  echo Installation failed with exit code %EXITCODE%. Scroll up for the error.
)
rem Keep the window open so a double-click user can read the output. NOPAUSE=1 skips this.
if not defined NOPAUSE pause
rem Pass the installer's exit code on to whoever called this file.
exit /b %EXITCODE%
