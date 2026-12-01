@echo off
rem Start Gufo LTX-2.5 INT8-ConvRot video server and Video Studio WebUI.
rem Usage:
rem   run-ltx25-int8.cmd                    Start server + Video Studio WebUI
rem   run-ltx25-int8.cmd -NoWebUi           Start backend server only (OpenAI-compatible /v1/videos)
rem   run-ltx25-int8.cmd -NoBrowser         Start server + WebUI without opening a browser tab
rem   run-ltx25-int8.cmd -Port 8080         Override WebUI port
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-ltx25.ps1" -ModelDir "D:\gufo-ltx25-int8" %*
