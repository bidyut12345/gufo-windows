@echo off
rem Start Gufo LLM server for DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS) with streamed experts and vision, 32K context, 1 session.
rem   run-deepseek.cmd                  serve on 127.0.0.1:8080 (AR, saves 4.72 GiB RAM for expert cache)
rem   run-deepseek.cmd -Dspark          enable DSpark speculative decoding
rem   run-deepseek.cmd -Install         finish/resume the model download into I:\gufo-deepseek-v41 first
rem   run-deepseek.cmd -Think off       disable thinking mode
rem   run-deepseek.cmd -HostAddr 0.0.0.0   listen on all interfaces
rem   run-deepseek.cmd -DryRun          print the command without starting
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows\run-deepseek.ps1" %*
