@echo off
rem Start Gufo Ming-Image-0.2-Design server and Image Studio WebUI.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-ming-image-0.2.ps1" -ModelLocation "C:\AI\gufo-image-models-ming-02" %*
