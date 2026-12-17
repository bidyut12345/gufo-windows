# Gufo for Windows v0.38.0 (AMD Strix Halo gfx1151)

High-performance native local LLM inference engine optimized for AMD Ryzen AI MAX+ 395 with Radeon 8060S (`gfx1151`) on Windows 11. Built natively with AMD TheRock ROCm 10.1.0.

---

### 🚀 Highlights in v0.38.0

- **Upstream Sync through `gufo-org/gufo` v0.35.0 & Windows Extensions**:
  - **Modular Model Extensions (API 0.3.27)**: Discovered source extension architecture separating core inference from model packages, alongside built-in `qwen35moe` support (see the **Supported Models** table below for all 13 models).
  - **AMD XDNA NPU Acceleration (`--npu`)**: Native XRT runtime execution for `EmbeddingGemma 2`, `Qwen3-ASR`, and `Qwen3-TTS`.
  - **Image & Multimodal Serving Upgrades**: True CFG, image-to-image, multi-reference edits, and LoRA support for `Qwen-Image-2.1`, A1111 (`/sdapi/v1/*`) image API endpoints, and `gufo model` weight downloads.
  - **Windows Additions**: Added `Inkling 2 Mini` (with DSpark), `LTX-2.5 INT8`, `SeedVR2` (3B / 7B), `ACE-Music V1 Flash` (with built-in `/music` Web UI), and `MiniMax H3` `Sulphur-3` (`S3`) video corrector, face refinement & tracking, and VLM frame analysis.
  - **Unified Text Provider & Runner Architecture**: Text serving and benchmarking leverage `ext::TextModelRunner` and `ext::ProbeTextProvider` under a shared scheduler, prompt cache, and HTTP layer, with Flash-Next dynamic YaRN (`--enable-yarn`) and MTP / DFlash-2 / DSpark speculative decoding.
- **Windows 11 & AMD TheRock ROCm 10.1.0 Toolchain**:
  - Full native build and runtime compatibility with ROCm 10.1.0 (Clang 24.0.0git) on Windows 11 x64.
  - App-local deployment of all required ROCm, vcpkg, and OpenMP runtime dependencies.
  - Integrated `qwen35moe` MoE engine and restored unsloth `UD-IQ4_XS` expert kernels (`IQ3_S`, `IQ4_XS`, `IQ4_NL`).
- **Web Chat Portal & Tool Permissions**:
  - Built-in Web UI with SQLite conversation persistence and sandboxed per-user workspaces (`UserData/`).
  - `/status`, `/busy`, and extended `/health` endpoints for orchestration and monitoring.

---

### 🧩 Supported Models

| Model | Extension / ID | Category | Formats & Key Capabilities |
| :--- | :--- | :--- | :--- |
| **Qwen3.8 Flash-Next** | `qwen38_flash_next` (`flash-next-q4`, `flash-next-iq4-xs`) | Text & Vision | Sharded GGUF (`UD-Q4_K_XL`, `UD-IQ4_XS`), MTP speculative decoding (`--speculative mtp --mtp-model`), LoRA (`--lora`), dynamic YaRN (`--enable-yarn`) |
| **Qwen3.8 27B** | `qwen` (`qwen27-q4`, `qwen27-q8`) | Text & Vision | `UD-Q4_K_XL` / `UD-Q8_K_XL` GGUF, DFlash-2 speculative decoding (`--dflash-model`) |
| **Ornith-1.5-35B / Qwen3.6-35B-A3B** | `qwen35moe` (built-in) | Text & Vision | Hybrid GDN + GQA MoE GGUF (`UD-IQ4_XS`, `UD-Q8_K_XL`), optional `mmproj` vision sidecar, in-file MTP speculative decoding |
| **Inkling 2 Mini** | `inkling2` (`inkling-2-mini`) | Text & Vision | Unsloth `UD-Q4_K_XL` GGUF + BF16 vision projector, DSpark speculative decoding (`--dspark-model`) |
| **DeepSeek V4 Flash** | `deepseek_v4_flash` (`deepseek4`) | Text | Flash 0731 mixed `IQ2XXS`/`Q2_K`/`Q8` GGUF, DSpark speculative decoding (`--dspark-model`) |
| **EmbeddingGemma 2** | `embedding_gemma2` (`embeddinggemma-2`) | Multimodal Embeddings | Text, image, audio, and video embeddings; BF16 safetensors; GPU & AMD XDNA NPU (`--npu`) |
| **Qwen3-ASR 1.7B** | `qwen3_asr` (`qwen3-asr`) | Speech-to-Text | BF16 safetensors; GPU & AMD XDNA NPU (`--npu`) |
| **Qwen3-TTS 12Hz 1.7B** | `qwen3_tts` (`qwen3-tts`) | Text-to-Speech | Voice instructions & reference voice cloning; BF16 safetensors; GPU & AMD XDNA NPU (`--npu`) |
| **ACE-Music V1 Flash** | `ace_music_v1_flash` (`ace-music-v1-flash`) | Music Generation | Text/lyrics to 48 kHz music (`Qwen3.5` Loop LM + Flash DiT + EarVAE2 decoder); BF16/F32 safetensors; built-in Music Web UI (`/music`) |
| **Qwen-Image-2.1 & Turbo** | `qwen_image_21` (`qwen-image-2.1`, `qwen-image-2.1-turbo`) | Image Generation & Editing | Standard & 8-step Turbo, true CFG, image-to-image, multi-reference edits, LoRA; BF16/FP8/INT8 safetensors; OpenAI & A1111 (`sdapi`) APIs |
| **MiniMax H3 (FL2VA / Ref2VA)** | `minimax_h3` (`minimax-h3`) | Audiovisual Video Generation | Text/keyframe (FL2VA) & reference (Ref2VA) audiovisual generation; BF16/FP8/INT8 safetensors; LoRA, `Sulphur-3` (`S3`) video corrector, face refinement & tracking, VLM frame analysis |
| **LTX-2.5 INT8** | `ltx_25` (`ltx-2.5`, `ltx-2.5-distilled`, `ltx-2.5-dev`) | Audiovisual Video Generation | Text/image to video with audio (`distilled` & `dev` INT8-ConvRot + Gemma 4 12B + Video/Audio VAEs), LoRA support |
| **SeedVR2 (3B / 7B)** | `seedvr2` (`seedvr2-3b`, `seedvr2-7b`) | Video Super-Resolution | 3B / 7B FP16/BF16 safetensors DiT + Causal 3D VAE video restoration and upscaling |

Additional third-party and community models can be installed via `gufo extension install <name>`.

---

### 📊 Measured Benchmarks: Qwen3.8 Flash-Next (Windows 11, ROCm 10.1.0, gfx1151)

**Model:** `Qwen3.8 Flash-Next UD-Q4_K_XL` (103.69 GiB)  
**Speculative Head:** `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`  
**Hardware:** AMD Ryzen AI MAX+ 395 (`gfx1151`), 128 GB Unified Memory  
**Platform:** Windows 11 x64, AMD TheRock ROCm 10.1.0 (HIP)  
**Model Load Time:** **17.47 s**

| Workload | Mode | Measured Throughput | Target Baseline (`BENCHMARKS.md`) |
|:---|:---|:---:|:---:|
| **pp2048** | Prompt Processing (Prefill) | **1,634.12 tok/s** | ~1,635 – 1,870 tok/s |
| **tg128** | Speculative Decode (MTP) | **61.57 tok/s** | ~62.6 tok/s (Candidate PR #877) |

---

### 📦 Quick Start

```powershell
# 1. Run prerequisites check
powershell -ExecutionPolicy Bypass -File tools\windows\check.ps1

# 2. Benchmark Qwen3.8 Flash-Next with MTP
.\bin\gufo.exe bench -p 2048 -n 128 `
  --model "C:\models\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" `
  --speculative mtp `
  --mtp-model "C:\models\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"

# 3. Launch HTTP Server & Web Chat Portal
.\bin\gufo.exe serve --host 0.0.0.0 --port 8080 llm `
  --model "C:\models\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" `
  --speculative mtp `
  --mtp-model "C:\models\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
```
