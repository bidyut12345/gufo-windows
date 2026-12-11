@echo off
rem Start Gufo Qwen3-ASR server and WebUI (audio file upload & live microphone).
rem   run-qwen3-asr.cmd              Run on GPU (default)
rem   run-qwen3-asr.cmd --npu        Run on XDNA NPU
rem   run-qwen3-asr.cmd --port 8090  Custom WebUI port
python "%~dp0run_qwen3_asr.py" --model "C:\AI\gufo-qwen3-asr" %*
