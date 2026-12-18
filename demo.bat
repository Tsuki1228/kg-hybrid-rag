@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "PY="
for /f "delims=" %%P in ('where python 2^>nul') do (
  echo %%P | findstr /i "WindowsApps" >nul
  if errorlevel 1 if not defined PY set "PY=%%P"
)
if not defined PY (
  for /d %%D in ("%USERPROFILE%\.workbuddy\binaries\python\versions\*") do (
    if exist "%%~D\python.exe" if not defined PY set "PY=%%~D\python.exe"
  )
)
if not defined PY (
  for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%~D\python.exe" if not defined PY set "PY=%%~D\python.exe"
  )
)
if not defined PY (
  for /f "delims=" %%P in ('where py 2^>nul') do if not defined PY set "PY=%%P"
)
if not defined PY (
  echo [ERROR] Python 3.10+ not found. Install Python and enable "Add to PATH".
  pause
  exit /b 1
)
"!PY!" scripts\demo.py --play --wait %*
if errorlevel 1 pause
