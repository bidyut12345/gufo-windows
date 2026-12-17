@echo off
setlocal
cd /d "%~dp0"
python run_maya2_native.py --model-dir "C:\AI\gufo-maya-research-maya2-native" %*
