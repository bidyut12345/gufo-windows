@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=python"
if exist "C:\venvs\maya2-rocm\Scripts\python.exe" set "PYTHON_EXE=C:\venvs\maya2-rocm\Scripts\python.exe"
"%PYTHON_EXE%" run_maya2_native.py --model-dir "C:\AI\gufo-maya-research-maya2-native" %*
