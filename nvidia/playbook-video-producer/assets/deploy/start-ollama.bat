@echo off
rem Start-Ollama.bat - start the Ollama server so it keeps Devstral loaded (OLLAMA_KEEP_ALIVE).
rem   .\Start-Ollama.bat            start it if it is not running
rem   .\Start-Ollama.bat restart    stop it and its model runners first, then start it fresh
rem   .\Start-Ollama.bat warm       start it, then load Devstral so the first Hermes message is fast
rem   .\Start-Ollama.bat check      only report; change nothing
rem Ollama reads OLLAMA_KEEP_ALIVE only when its server starts, and a server inherits the environment of the
rem window that started it, so this file sets it itself instead of relying on a saved variable.
setlocal
set "MODEL=devstral-small-2:hermes-static"
set "OLLAMA_KEEP_ALIVE=-1"

set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA%" for /f "delims=" %%I in ('where ollama 2^>nul') do set "OLLAMA=%%I"
if not exist "%OLLAMA%" (
  echo Could not find ollama.exe. Install the Ollama Windows app from https://ollama.com/download/windows
  goto :end
)

set "RESTART=" & set "WARM=" & set "CHECK="
for %%A in (%*) do (
  if /i "%%A"=="restart" set "RESTART=1"
  if /i "%%A"=="warm" set "WARM=1"
  if /i "%%A"=="check" set "CHECK=1"
)

call :up
if "%CHECK%"=="1" (
  if "%UP%"=="1" ( echo Ollama is running. ) else ( echo Ollama is NOT running. )
  echo OLLAMA_KEEP_ALIVE for a new server would be %OLLAMA_KEEP_ALIVE%.
  if "%UP%"=="1" "%OLLAMA%" ps
  goto :end
)

if "%RESTART%"=="1" if "%UP%"=="1" (
  echo Stopping Ollama and its model runners...
  taskkill /f /im "ollama app.exe" >nul 2>&1
  taskkill /f /im ollama.exe >nul 2>&1
  powershell -NoProfile -Command "Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\Programs\Ollama\*' } | Stop-Process -Force"
  timeout /t 3 /nobreak >nul
  call :up
)

if "%UP%"=="1" (
  echo Ollama is already running. If its keep-alive is not what you expect, run: .\Start-Ollama.bat restart
  goto :ready
)

echo Starting Ollama with OLLAMA_KEEP_ALIVE=%OLLAMA_KEEP_ALIVE% ...
powershell -NoProfile -Command "Start-Process -FilePath $env:OLLAMA -ArgumentList 'serve' -WindowStyle Hidden"
set /a TRIES=0
:wait
call :up
if "%UP%"=="1" goto :ready
set /a TRIES+=1
if %TRIES% geq 30 (
  echo Ollama did not answer on 127.0.0.1:11434 after 30 seconds.
  echo Run "%OLLAMA%" serve in a window to see why.
  goto :end
)
timeout /t 1 /nobreak >nul
goto :wait

:ready
echo Ollama is running.
if "%WARM%"=="1" (
  echo Loading %MODEL% ^(the first time takes a minute or two^)...
  "%OLLAMA%" run %MODEL% "say ok"
)
"%OLLAMA%" ps
echo.
echo In ollama ps, UNTIL should show Forever once Devstral is loaded. A finite duration means this server has a different keep-alive or a request overrode it. To apply this script setting, run .\Start-Ollama.bat restart warm.
goto :end

:up
set "UP="
curl.exe -s -m 2 http://127.0.0.1:11434/api/version >nul 2>&1 && set "UP=1"
exit /b 0

:end
echo.
pause
endlocal
