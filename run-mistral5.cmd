@echo off
rem Start Gufo LLM server for Mistral 5 (Unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL + MTP + mmproj), 32K context, 1 session.
rem   run-mistral5.cmd                    32K context, 1 session on 127.0.0.1:8080 (MTP + Vision enabled)
rem   run-mistral5.cmd -Think off         disable thinking mode
rem   run-mistral5.cmd -NoMtp             disable MTP speculative decoding
rem   run-mistral5.cmd -NoVision          disable mmproj vision encoder
rem   run-mistral5.cmd -Mmproj path       override mmproj GGUF path
rem   run-mistral5.cmd -Lora path[:scale] apply a NInfer direction adapter GGUF
rem   run-mistral5.cmd -HostAddr 0.0.0.0  listen on all interfaces
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-mistral5.ps1" -ModelDir "C:\AI\gufo-model-nemochok-95b-unsloth" %*
