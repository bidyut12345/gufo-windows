@echo off
setlocal EnableExtensions
rem Start Gufo Original MiniMax H3 Ref2VA Pruned BF16 video server and Video Studio WebUI.
set "MODEL_DIR=C:\AI\gufo-video-ref2va-models-int8\models\MiniMax-H3"
set "JOBS_ROOT=C:\AI\gufo-video-ref2va-models-int8\video-jobs"
set "MANIFEST=C:\AI\gufo-video-ref2va-models-int8\MINIMAX_H3_REF2VA_BF16.source-manifest.json"

if not exist "%MANIFEST%" (
  echo Manifest not found: "%MANIFEST%"
  exit /b 1
)

echo Starting Original MiniMax H3 Ref2VA Pruned BF16...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-minimax-h3.ps1" -Ref2VA -NoS3Corrector -ModelDir "%MODEL_DIR%" -ManifestPath "%MANIFEST%" -JobsRoot "%JOBS_ROOT%" %*
