# ComfyUI Workflows (Verified Drag-and-Drop UI + Headless API)

Both workflows below were built, round-trip tested (`loadGraphData` + `graphToPrompt`), and exported directly from the live **ComfyUI `0.49.1`** frontend.

- **Drag & Drop into ComfyUI Browser UI**: Use the standard `.json` files below. All dynamic `MiniMaxH3ReferenceToVideo` autogrow slots (`ref_images.ref_image_0`, `ref_videos.ref_video_0`) stay wired on import—just select your downloaded model checkpoints and input image/video in the left column and click **Run**.
- **Headless `/prompt` API Automation**: Matching `*_api.json` files are also included in this folder.

## 1. MiniMax H3 (`FastH3 8-step + VSA 10%`) Ref2VA
- **UI Graph (Drag & Drop)**: [`minimax_h3_fasth3_8step_vsa10_ref2va.json`](minimax_h3_fasth3_8step_vsa10_ref2va.json) *(18 nodes, 22 links, `1280×736 @ 24fps`, `175f`)*
- **API Format (`/prompt`)**: [`minimax_h3_fasth3_8step_vsa10_ref2va_api.json`](minimax_h3_fasth3_8step_vsa10_ref2va_api.json)
- **Model Stack**:
  - UNet: `fasth3_omniref_8step_pruned_int8_convrot.safetensors`
  - Text Encoder: **Stock** official ComfyUI `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (or `int8_convrot` on non-Blackwell GPUs). Avoid swapping in uncensored/heretic encoders—they degrade reference grounding and hand fidelity.
  - VAEs: `minimax_h3_video_vae_int8_convrot.safetensors` + `minimax_h3_audio_vae_fp32.safetensors`
  - Attention: `ModelAttentionBackend ("comfy kitchen attention")` + `BlockSparseAttention (selection="vsa", keep_percent=10.0)`
  - Sampler: `euler` / `simple`, `8 steps`, `shift_video=12.0`, `shift_audio=3.0`
- **Measured Speed & Cost**: ~`5.3 min` (`$0.24` compute) on rented 96GB RTX PRO 6000 Blackwell (`$2.69/hr`).

## 2. `RelayVSR x2` INT8 1-Step Upscaler
- **UI Graph (Drag & Drop)**: [`relayvsr_x2_int8_1step.json`](relayvsr_x2_int8_1step.json) *(7 nodes, 10 links, `854×480` → `1708×960`)*
- **API Format (`/prompt`)**: [`relayvsr_x2_int8_1step_api.json`](relayvsr_x2_int8_1step_api.json)
- **Models (`huggingface.co/Comfy-Org/RelayVSR`)**:
  - `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` (`5.16 GB`)
  - `vae/relayvsr_flash_vae_x2_fp32.safetensors` (`128 MB`)
- **Settings**: `1 step`, `cfg=1.0`, `euler` / `simple`, `VSRDecode(detail=0.75)`, `crf=15` (`~22.6s`, `$0.074` on RTX 4090).
- **Audio Remux**: `RelayVSR` outputs video-only; copy original audio losslessly afterward with `ffmpeg -y -i upscaled.mp4 -i raw.mp4 -map 0:v:0 -map 1:a:0 -c copy out.mp4`.
