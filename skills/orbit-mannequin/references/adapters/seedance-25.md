# Seedance 2.5 (`480p`) + ComfyUI `RelayVSR x2` Adapter

If you need **100% strict 3D pose, body-facing, and weapon handedness lock** through a full 0°→145° orbit (where open-weight MiniMax H3 can occasionally swap hands behind the back), the most cost-effective high-resolution route is **Seedance 2.5 at `480p` + local/cloud `RelayVSR x2` (`1708×960`)**.

## Cost Math (Measured on 7s `175f` 145° Orbit Clip)

| Route | Output Resolution | Measured Cost | Notes |
|---|---:|---:|---|
| Seedance 2.5 Native `720p` (`7s`) | `1280×720` | `~$3.60` | Expensive per retry |
| **Seedance 2.5 `480p` + `RelayVSR x2`** | **`1708×960`** | **`$1.724`** (`$1.65` + `$0.074`) | **52% cheaper**, higher resolution, cinema-sharp, lossless original audio |
| MiniMax H3 (`FastH3 8-step + VSA 10%`) | `1280×720` | **`$0.24`** | 7× cheaper & rich 3D parallax, but verify late-orbit handedness |

## Prompting Tip

- Reference your uploaded `orbit-mannequin` graybox cleanly as motion + camera reference (`<Video 1>`) alongside your character/scene keyframe (`<Image 1>`).
- Explicitly state prop handedness (e.g., `"holding the straight sword strictly in her right hand throughout the entire 145-degree camera orbit"`) and keep prompts concise without conflicting timestamp tables.

## Lossless-Look `RelayVSR x2` Upscale (`workflows/relayvsr_x2_int8_1step_api.json`)

- **Hardware**: Fits on 16GB–24GB GPUs (`~14 GB` VRAM peak with INT8 + Flash VAE `5.29 GB` total).
- **Speed**: **`22.6s`** inference for `169f` (`854×480` → `1708×960`) on RTX 4090 (`$0.074` billed on a 5m44s cloud pod).
- **Settings**: `1 step`, `cfg=1.0`, `euler` / `simple`, `VSRDecode(detail=0.75)`, `crf=15`.
- **Audio Preservation**: `RelayVSR` outputs video-only. Remux the original Seedance `32kHz AAC` audio track losslessly:
  ```bash
  ffmpeg -y -i upscaled_1708x960.mp4 -i seedance_480p_raw.mp4 \
    -map 0:v:0 -map 1:a:0 -c:v copy -c:a copy -movflags +faststart final_1708x960_audio.mp4
  ```
- **Caveat**: `RelayVSR` is a **detail sharpener**, not a heavy generative regenerator. It shines on clean AI-generated `480p` footage (like Seedance 2.5) without swapping faces or adding plastic skin, whereas heavily block-corrupted old footage needs a light ffmpeg deblock pre-pass first.
