# Gufo for Windows v0.39.0 (AMD Strix Halo gfx1151)

High-performance native local LLM inference engine optimized for AMD Ryzen AI MAX+ 395 with Radeon 8060S (`gfx1151`) on Windows 11. Built natively with AMD TheRock ROCm 10.1.0.

---

### 🚀 Highlights in v0.39.0

- **New Model — NemoChonk-Nano-95B-A7B Preview (Mistral 5, `nemochonk`)**:
  - Full support for `UD-Q4_K_XL` (Unsloth) and `Q4_K_M` (AtomicChat) sharded GGUFs, including `run-mistral5.cmd` / `tools/windows/run-mistral5.ps1`.
  - **MTP Speculative Decoding** (`--speculative mtp --mtp-model`) and optional **AR mode** (`-NoMtp`).
  - **Pixtral Multimodal Vision** (`--mmproj mmproj-BF16.gguf`) with wave32 BF16 WMMA attention (`bidirectional_mha_wmma_128_k`) and custom wave32 BF16 WMMA linear GEMM (`gemm_bf16_wmma_k`, **5.36× faster** than Windows `hipblasGemmEx(HIP_R_16BF)`, **`18.2 TFLOP/s`**), cutting `1540×1540` (`12,100`-patch) image encoding to **`6.55 s`**.
  - **Native Mistral v15 Tool Calling** (`[TOOL_CALLS]<name>[ARGS]<json>`) with close-free JSON tool syntax support in `json_constraint` and verified end-to-end tool loops in both MTP and AR modes.
  - **`gfx1151` Kernel Optimizations** (vs. initial unoptimized port):
    - Vectorized `gemv_q8_0_k`, LUT-free register-decoded `moe_mxfp4_single_k` / `moe_mxfp4_compact_k` (fused `ClampedReluSqr`), and sliced `gemv_f32_k<S, kCols>` (**3.79× faster** MoE router verify: `7.54 ms → 1.99 ms`).
    - Wave32 FP16 WMMA Lightning Indexer, deterministic 12-bit radix `topk_radix_k` (+ GPU `TopKCandidates` top-64 draft extraction), and FlashDecoding Split-KV `mqa_attention_wmma_k`.
    - `float4`-vectorized `wide_res_*` with fused `WideResReadRmsNormDual` (`150.4 ms → 109.5 ms`), pipelined fused `gdp_prefill_fused_k` (`251.1 ms → 89.6 ms`, **2.80× faster**), and narrow FP16 WMMA `wmma_q8_narrow_k` (`mqa_ik` `5.58 ms → 2.89 ms`).
    - Raised `Engine::kMaxChunk` to `4096` and `kMaxScoreFloats` to `32M`, eliminating the long-context prefill cliff (`633.1 t/s → 1,407.2 t/s` at `38–45K` depth).
- **New Model — DeepSeek V4.1 Flash (`deepseek41flash`)**:
  - Added in commits `74907e01` / `9414a547`: Unsloth `UD-IQ2_XXS`, `UD-Q2_K_XL`, and `UD-Q4_K_XL` GGUFs with SSD-streamed routed experts, Engram n-gram lookup, DSpark speculative decoding, and vision projector support (`mmproj-BF16.gguf`).
- **Existing v0.38.0 Capabilities Retained**:
  - Modular model extensions, AMD XDNA NPU acceleration (`--npu`) for EmbeddingGemma 2 / Qwen3-ASR / Qwen3-TTS, ACE-Music V1 Flash (`/music`), Qwen-Image-2.1 & Turbo, MiniMax H3 (FL2VA / Ref2VA / Sulphur-3), LTX-2.5 INT8, SeedVR2 (3B / 7B), Web Chat Portal, and SQLite persistence.

---

### 🧩 Supported Models (15)

| Model | Extension / ID | Category | Formats & Key Capabilities |
| :--- | :--- | :--- | :--- |
| **Qwen3.8 Flash-Next** | `qwen38_flash_next` (`flash-next-q4`, `flash-next-iq4-xs`) | Text & Vision | Sharded GGUF (`UD-Q4_K_XL`, `UD-IQ4_XS`), MTP speculative decoding (`--speculative mtp --mtp-model`), LoRA (`--lora`), dynamic YaRN (`--enable-yarn`) |
| **Qwen3.8 27B** | `qwen` (`qwen27-q4`, `qwen27-q8`) | Text & Vision | `UD-Q4_K_XL` / `UD-Q8_K_XL` GGUF, DFlash-2 speculative decoding (`--dflash-model`) |
| **Ornith-1.5-35B / Qwen3.6-35B-A3B** | `qwen35moe` (built-in) | Text & Vision | Hybrid GDN + GQA MoE GGUF (`UD-IQ4_XS`, `UD-Q8_K_XL`), optional `mmproj` vision sidecar, in-file MTP speculative decoding |
| **Inkling 2 Mini** | `inkling2` (`inkling-2-mini`) | Text & Vision | Unsloth `UD-Q4_K_XL` GGUF + BF16 vision projector, DSpark speculative decoding (`--dspark-model`) |
| **DeepSeek V4 Flash** | `deepseek_v4_flash` (`deepseek4`) | Text | Flash 0731 mixed `IQ2XXS`/`Q2_K`/`Q8` GGUF, DSpark speculative decoding (`--dspark-model`) |
| **DeepSeek V4.1 Flash** | `deepseek41flash` (`deepseek41`, `deepseek41-q2`, `deepseek41-q4`) | Text & Vision | Flash 1214 `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-Q4_K_XL` GGUF, SSD-streamed experts + Engram, DSpark (`--dspark-model`), `--mmproj` vision |
| **NemoChonk-Nano-95B-A7B (Mistral 5)** | `nemochonk` (`nemochonk-nano-95b-q4`) | Text & Vision | Sharded GGUF (`UD-Q4_K_XL`, `Q4_K_M`), MTP (`--speculative mtp --mtp-model`), Pixtral `--mmproj` vision, native `[TOOL_CALLS]` tool calling |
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

### 📊 Measured Benchmarks (Windows 11, ROCm 10.1.0, Strix Halo `gfx1151`)

**Hardware:** AMD Ryzen AI MAX+ 395 (`gfx1151`), 128 GB Unified Memory  
**Platform:** Windows 11 x64, AMD TheRock ROCm 10.1.0 (HIP), `build/windows-release/gufo.exe`  
**Date:** December 19, 2026

#### NemoChonk-Nano-95B-A7B Preview (`UD-Q4_K_XL` + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0` + `mmproj-BF16`)

Model load time: **~16.5 s (MTP)** / **~14.5 s (AR)**.

| Benchmark (`d=0`, `n=128`) | Mode | Prompt (`pp`) | Decode (`tg`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `pp512` / `tg128` | MTP (greedy) | `1,344.96 t/s` | **`67.39 t/s`** | `temp=0.0` |
| `pp2048` / `tg128` | MTP (greedy) | **`1,575.55 t/s`** | `58.92 t/s` | `temp=0.0` |
| `pp4096` / `tg128` | MTP (greedy) | `1,533.97 t/s` | `63.61 t/s` | `temp=0.0` |
| `pp512` / `tg128` | MTP (defaults) | `1,336.09 t/s` | `63.64 t/s` | `temp=0.7, top_p=0.95, top_k=0, min_p=0.01` |
| `pp2048` / `tg128` | MTP (defaults) | `1,561.49 t/s` | `59.65 t/s` | `temp=0.7, top_p=0.95, top_k=0, min_p=0.01` |
| `pp4096` / `tg128` | MTP (defaults) | `1,527.83 t/s` | `60.57 t/s` | `temp=0.7, top_p=0.95, top_k=0, min_p=0.01` |
| `pp2048` / `tg128` | MTP (`top_k=20`) | `1,544.70 t/s` | `61.06 t/s` | `temp=0.7, top_p=0.95, top_k=20, min_p=0.01` |
| `pp4096` / `tg128` | MTP (`top_k=20`) | `1,532.85 t/s` | `61.17 t/s` | `temp=0.7, top_p=0.95, top_k=20, min_p=0.01` |
| `pp512` / `tg128` | AR (defaults) | `1,393.65 t/s` | `33.70 t/s` | `temp=0.7, top_p=0.95, top_k=0, min_p=0.01` |
| `pp2048` / `tg128` | AR (defaults) | **`1,620.15 t/s`** | `32.38 t/s` | `temp=0.7, top_p=0.95, top_k=0, min_p=0.01` |
| `pp4096` / `tg128` | AR (defaults) | `1,576.96 t/s` | `32.28 t/s` | `temp=0.7, top_p=0.95, top_k=0, min_p=0.01` |
| `pp2048` / `tg128` | AR (greedy) | **`1,617.19 t/s`** | `32.22 t/s` | `temp=0.0` |

**Long-Context & Vision (HTTP `/v1/chat/completions`, `temp=0.7, top_k=20`):**

| Workload | Mode | Prompt (`pp`) | Decode (`tg`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| 52,130 tok needle recall | MTP + Vision | `1,426.2 t/s` | `38.49 t/s` | `36.6 s` TTFT, `1,447 → 1,407 t/s` across `0–45K`, exact recall |
| 63,423 tok varied prompt (`n=512`) | MTP + Vision | `1,394.4 t/s` | `32.82 t/s` | `45.5 s` prefill, `64.7 ms/round`, `37.6%` draft acceptance |
| 63,423 tok varied prompt (`n=512`) | AR (`-NoMtp`) | `1,426.9 t/s` | `31.37 t/s` | `44.5 s` prefill, `31.88 ms/tok` |
| `1540×1540` image (`12,100` patches) | Vision + MTP | `357.5 t/s` | `46.77 t/s` | **`6.55 s` ViT encode** (`10.25 s` total) |

**Optimization delta vs. initial NemoChonk port (`d=0, temp=0.7, top_k=20`):**
- MTP `pp2048`: `1,185.62 → 1,544.70–1,554.02 t/s` (**+30–31%**)
- MTP `tg128`: `38.97 → 61.06–64.07 t/s` (**+57–64%**)
- AR `pp2048`: `1,215.12 → 1,578.72 t/s` (**+30%**)
- Long-context PP @ `38–45K`: `633.1 → 1,407.2 t/s` (**2.22×**)
- `1540×1540` ViT encode: `~37.3 s → 6.55 s` (**~5.7×**)

#### Qwen3.8 Flash-Next Reference (`v0.38.0`, `UD-Q4_K_XL` + `mtp-Qwen3.8-Flash-Next-shared-Q8_0`)

| Workload | Mode | Measured Throughput |
| :--- | :--- | :---: |
| **pp2048** | Prompt Processing (Prefill) | **1,634.12 tok/s** |
| **tg128** | Speculative Decode (MTP) | **61.57 tok/s** |

---

### 📦 Quick Start

```powershell
# 1. Run prerequisites check
powershell -ExecutionPolicy Bypass -File tools\windows\check.ps1

# 2. Benchmark NemoChonk-Nano-95B-A7B (Mistral 5) with MTP
.\bin\gufo.exe bench -p 2048 -n 128 `
  --model "C:\models\NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" `
  --speculative mtp `
  --mtp-model "C:\models\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"

# 3. Serve NemoChonk-Nano-95B-A7B (MTP + Vision + Tool Calling)
.\bin\gufo.exe serve --host 0.0.0.0 --port 8080 llm `
  --model "C:\models\NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" `
  --mmproj "C:\models\mmproj-BF16.gguf" `
  --speculative mtp `
  --mtp-model "C:\models\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
```
> Tip: For coding turns where MTP draft acceptance stays below ~35%, pass `--speculative none` (or `-NoMtp` to `run-mistral5.cmd`) for flat **`31.4 t/s`** AR decode at 63K context.
