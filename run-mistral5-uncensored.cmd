@echo off
rem Start Gufo LLM server for Mistral 5 (Unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL + MTP + mmproj)
rem with the WaveCut OpenUncensored direction adapter enabled.
rem   run-mistral5-uncensored.cmd                    default scale 1.0 on 127.0.0.1:8080
rem   run-mistral5-uncensored.cmd -Lora "C:\AI\gufo-model-nemochok-95b-unsloth\NemoChonk-Nano-95B-A7B-OpenUncensored.gguf:0.5"
rem   run-mistral5-uncensored.cmd -Think off         disable thinking mode
rem   run-mistral5-uncensored.cmd -NoMtp             disable MTP speculative decoding
rem   run-mistral5-uncensored.cmd -NoVision          disable mmproj vision encoder
rem   run-mistral5-uncensored.cmd -HostAddr 0.0.0.0  listen on all interfaces
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-mistral5.ps1" -ModelDir "C:\AI\gufo-model-nemochok-95b-unsloth" -Lora "C:\AI\gufo-model-nemochok-95b-unsloth\NemoChonk-Nano-95B-A7B-OpenUncensored.gguf" %*
