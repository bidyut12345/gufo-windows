@echo off
setlocal EnableExtensions
rem Legacy wrapper: forwards to Original MiniMax H3 Ref2VA Pruned BF16 (transformer migrated to BF16; text encoder remains INT8).
set "MODEL_DIR=C:\AI\gufo-video-ref2va-models-int8\models\MiniMax-H3"
set "JOBS_ROOT=C:\AI\gufo-video-ref2va-models-int8\video-jobs"
set "MANIFEST=C:\AI\gufo-video-ref2va-models-int8\MINIMAX_H3_REF2VA_BF16.source-manifest.json"
set "ORIG_MANIFEST=%MANIFEST%"

if /I "%~1"=="original" shift
if /I "%~1"=="-original" shift
if /I "%~1"=="--original" shift
if /I "%~1"=="minimax" shift
if /I "%~1"=="-minimax" shift
if /I "%~1"=="--minimax" shift

set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto args_done
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto collect_args
:args_done

call "%~dp0run-minimax-h3-ref2va-bf16.cmd"%EXTRA_ARGS%
