@echo off
setlocal EnableExtensions
rem Start Gufo LTX-2.5 Uncensored ROCmFPX video server.
rem Usage:
rem   run-ltx25-int8-uncensored.cmd [extra gufo serve video args...]

set "MODEL_DIR=D:\gufo-ltx25-int8-uncensored"
set "GUFO_BIN=%~dp0build\windows-release\gufo.exe"
if not exist "%GUFO_BIN%" set "GUFO_BIN=%~dp0build\release\gufo.exe"

if not exist "%GUFO_BIN%" (
  echo Gufo binary not found at "%GUFO_BIN%".
  exit /b 1
)
if not exist "%MODEL_DIR%" (
  echo LTX-2.5 uncensored model directory not found: "%MODEL_DIR%".
  exit /b 1
)

echo Starting LTX-2.5 Uncensored ROCmFPX video server...
"%GUFO_BIN%" serve video --model "%MODEL_DIR%" %*
