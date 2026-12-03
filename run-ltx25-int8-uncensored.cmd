@echo off
rem Start Gufo LTX-2.5 Uncensored ROCmFPX video server and Video Studio WebUI.
rem Usage:
rem   run-ltx25-int8-uncensored.cmd                    Start server + Video Studio WebUI
rem   run-ltx25-int8-uncensored.cmd -NoWebUi           Start backend server only (OpenAI-compatible /v1/videos)
rem   run-ltx25-int8-uncensored.cmd -NoBrowser         Start server + WebUI without opening a browser tab
rem   run-ltx25-int8-uncensored.cmd -Port 8080         Override WebUI port
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-ltx25.ps1" -ModelDir "C:\AI\gufo-ltx25-int8-uncensored" %*
