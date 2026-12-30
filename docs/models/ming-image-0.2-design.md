# Ming-Image-0.2-Design

Ming-Image-0.2-Design generates high-resolution visual design images, UI mockups,
posters, typography, and native RGBA transparent assets behind Gufo's OpenAI
Images API and A1111 `/sdapi/v1/` API.

## Architecture and weights

The checkpoint combines:

- **6B S3-DiT transformer (`transformer/`):** 30 single-stream transformer
  blocks (`dim = 3840`, 30 heads × 128) + 2 noise refiner blocks + 2 context
  refiner blocks (`zero_masked` alignment padding). Runs natively in BF16.
- **Text encoder (`text_encoders/*.safetensors` or split `mllm/` + `connector/` + `mlp/`):**
  20-layer `BailingMoeV2` (256-expert MoE, top-8 routing, shared expert) +
  28-layer non-causal Qwen2-1.5B connector + DirectVLM multi-layer projections
  (layers 5, 12, 20). Supports both unquantized BF16 and ComfyUI INT8 ConvRot-256
  checkpoints, streaming only active MoE expert slices per prompt to keep GPU
  memory bounded.
- **4-channel RGBA VAE (`vae/`):** `AutoencoderKLQwenImage` (`base_dim = 96`,
  `z_dim = 16`, `scaling_factor = 8.0064`), outputting native RGBA pixels.

## Run

```sh
gufo serve image --model C:\AI\gufo-image-models-ming-02 \
  --served-model-name Ming-Image-0.2-Design --port 8080
```

Or on Windows with the Image Studio WebUI:

```cmd
run-ming-image-0.2.cmd
```

## Settings

| Setting | Behavior |
| --- | --- |
| `size` | Multiples of 32 up to 4096 per side (4 megapixels max). Default `1024x1024`; `2048x2048` and 2K aspect ratios are supported. |
| `steps` | 12 by default (range 2–100), using dynamic exponential flow-matching shift. |
| `guidance_scale` | 1.0 by default (off). Above 1.0 runs classifier-free guidance. |
| `background` | `auto` or `transparent` preserves native RGBA alpha; `opaque` composites over white. |
| `strength` | 0.01–1.0; below 1.0 encodes `image` via the RGBA VAE and denoises the schedule tail. |
