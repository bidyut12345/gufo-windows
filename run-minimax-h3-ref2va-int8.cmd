@echo off
setlocal EnableExtensions
rem Start Gufo MiniMax H3 Ref2VA video server and Video Studio WebUI.
rem Usage:
rem   run-minimax-h3-ref2va-int8.cmd              (interactive menu; Enter = Sulphur-3)
rem   run-minimax-h3-ref2va-int8.cmd s3           (start Sulphur-3 Ref2VA INT8)
rem   run-minimax-h3-ref2va-int8.cmd original     (start Original MiniMax H3 Ref2VA FP8/INT8)

set "MODEL_DIR=C:\AI\gufo-video-ref2va-models-int8\models\MiniMax-H3"
set "JOBS_ROOT=C:\AI\gufo-video-ref2va-models-int8\video-jobs"
set "S3_MANIFEST=C:\AI\gufo-video-ref2va-models-int8\MINIMAX_H3_REF2VA_S3_INT8.source-manifest.json"
set "ORIG_MANIFEST=C:\AI\gufo-video-ref2va-models-int8\MINIMAX_H3_REF2VA_FP8.source-manifest.json"

set "MODEL_CHOICE="
set "SHIFT_FIRST=0"

if /I "%~1"=="s3" (
  set "MODEL_CHOICE=1"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="-s3" (
  set "MODEL_CHOICE=1"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="--s3" (
  set "MODEL_CHOICE=1"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="original" (
  set "MODEL_CHOICE=2"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="-original" (
  set "MODEL_CHOICE=2"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="--original" (
  set "MODEL_CHOICE=2"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="minimax" (
  set "MODEL_CHOICE=2"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="-minimax" (
  set "MODEL_CHOICE=2"
  set "SHIFT_FIRST=1"
) else if /I "%~1"=="--minimax" (
  set "MODEL_CHOICE=2"
  set "SHIFT_FIRST=1"
)

if "%SHIFT_FIRST%"=="1" shift

set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto args_done
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto collect_args
:args_done

if not defined MODEL_CHOICE (
  echo.
  echo Select MiniMax H3 Ref2VA model:
  echo   [1] Sulphur-3 Ref2VA INT8 ^(default, auto-select in 5s^)
  echo   [2] Original MiniMax H3 Ref2VA FP8/INT8
  choice /c 12 /n /t 5 /d 1 /cs /m "Enter choice [1/2, default=1]: "
  if errorlevel 2 (set "MODEL_CHOICE=2") else (set "MODEL_CHOICE=1")
)

if "%MODEL_CHOICE%"=="" set "MODEL_CHOICE=1"

if "%MODEL_CHOICE%"=="1" (
  set "MANIFEST=%S3_MANIFEST%"
  set "MODEL_LABEL=Sulphur-3 Ref2VA INT8"
) else if "%MODEL_CHOICE%"=="2" (
  set "MANIFEST=%ORIG_MANIFEST%"
  set "MODEL_LABEL=Original MiniMax H3 Ref2VA FP8/INT8"
) else (
  echo Invalid selection "%MODEL_CHOICE%". Expected 1 ^(Sulphur-3^) or 2 ^(Original^).
  exit /b 1
)

if not exist "%MANIFEST%" (
  echo Manifest not found: "%MANIFEST%"
  exit /b 1
)

echo Starting %MODEL_LABEL%...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-minimax-h3.ps1" -Ref2VA -ModelDir "%MODEL_DIR%" -ManifestPath "%MANIFEST%" -JobsRoot "%JOBS_ROOT%"%EXTRA_ARGS%
