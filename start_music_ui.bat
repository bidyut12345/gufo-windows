@echo off
setlocal
if "%GUFO_MUSIC_MODELS%"=="" set GUFO_MUSIC_MODELS=C:\AI\gufo-acemusic-v1-Models
if "%GUFO_PORT%"=="" set GUFO_PORT=8080
set "GUFO_BIN_DIR=%~dp0build\windows-release"
set "PATH=%GUFO_BIN_DIR%;%PATH%"
if exist "C:\TheRock\build\bin" set "PATH=C:\TheRock\build\bin;%PATH%"
echo Starting Gufo Music Server and Web UI at http://127.0.0.1:%GUFO_PORT%/
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){Start-Sleep -Milliseconds 300;try{$r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:%GUFO_PORT%/health' -TimeoutSec 1;if($r.StatusCode -eq 200){Start-Process 'http://127.0.0.1:%GUFO_PORT%/';break}}catch{}}"
"%GUFO_BIN_DIR%\gufo.exe" serve tts --model "%GUFO_MUSIC_MODELS%" --port %GUFO_PORT%
