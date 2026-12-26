<div align="center">

# orbit-mannequin

**Your reference video was shot on a static tripod. Your final AI shot shouldn't be.**

Turn any single-person clip into a camera-free 3D mannequin (`0° -> +145°` orbit, 3/4, or static) on a free Google Colab T4 (`$0`, zero SMPL-X registration), locked to exact `24.00fps` (`17k+5` grid) for **MiniMax H3** and **Seedance 2.5**.

[繁體中文](README.zh-TW.md) · [**▶ Open in Google Colab (Free T4)**](https://colab.research.google.com/github/blackai-dev/orbit-mannequin/blob/main/colab/Orbit_Mannequin_Colab.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/orbit-mannequin/blob/main/colab/Orbit_Mannequin_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-16a34a?style=flat-square)](LICENSE)
[![Tests](https://github.com/blackai-dev/orbit-mannequin/actions/workflows/tests.yml/badge.svg)](https://github.com/blackai-dev/orbit-mannequin/actions/workflows/tests.yml)
[![Zero SMPL-X](https://img.shields.io/badge/SMPL--X-Zero%20Required-2563eb?style=flat-square)](#license-boundary)
[![Weights: BYOW](https://img.shields.io/badge/Weights-BYOW%20(None%20Bundled)-475569?style=flat-square)](THIRD_PARTY_NOTICES.md)

<br>

![145-degree 3D orbit mannequin showcase](assets/hero_orbit145_showcase.gif)

</div>

---

## Why 3D World-Space Beats V2V Mannequin Tools

V2V white-model tools (like `mannequin-master`) repaint your source video's 2D pixels frame by frame. You pay once to strip the footage into a mannequin, pay again to render the final scene, and your camera stays welded to the original phone angle.

`orbit-mannequin` breaks that lock:

1. **Extract true 3D motion once (`$0` on free Colab T4, ~2.5-5 min):** Runs `NVIDIA GEM-X + SOMA-X` (no SMPL / SMPL-X / MANO registration or gated downloads) to recover world-space 3D motion into one reusable `.npz`.
2. **Sweep the camera anywhere in Blender:** Drops the performer into a 360° neutral matte-gray cyclorama with optional rigid 3D props (e.g., a straight sword bound to the SOMA77 right hand) and renders any trajectory (`0° -> +145°` orbit, 3/4 view, or static).
3. **Feed one plate into any Ref2VA engine:** Exports exact `24.00fps` video snapped to the `17k+5` latent grid so MiniMax H3 and Seedance 2.5 don't drift on timing or bleed mannequin colors into your scene.

---

## Case Study: 1 Static Phone Clip -> 145° 3D Orbit -> 2 Worlds, 2 Engines

We took one static vertical phone clip of a swordswoman, extracted world-space 3D motion on a free Colab T4 (`$0`), bound a 3D straight sword to her right hand, and rendered a single `1280x720 @ 24fps` (`175f`) `0° -> +145°` orbit graybox.

Then we fed that **exact same graybox plate** into two different video engines and two completely different worlds:

![Orbit 145 comparison grid](assets/orbit145_comparison_grid.jpg)

| Downstream Engine | Resolution & Setup | Measured Cost | What Held Up | Honest Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **Seedance 2.5 `480p` + ComfyUI `RelayVSR x2`** | `1708x960` (`$1.65` API + `$0.074` 1-step x2 upscale) | **`$1.72`** *(52% cheaper than native `720p` at `$3.60`)* | 100% locked 3D body facing and right-hand sword handedness all the way to `+145°`. | Still ~7x pricier per clip than self-hosted H3. |
| **MiniMax H3 (`FastH3 8-step + VSA 10%`)** | `1280x720` self-hosted on rented RTX PRO 6000 Blackwell | **`$0.24`** *(7x cheaper)* | Deep 3D architectural parallax across both a Song Dynasty snow courtyard and a Nordic rain sky-terrace. | Pure FastH3 swapped the sword to the opposite hand late in the orbit (`f=165`). |

Same `$0` graybox. Zero tripod lock. You choose whether a shot needs `$0.24` parallax speed or `$1.72` prop-handedness lock.

---

## 3-Step Quickstart

### 1. Generate Your 3D Orbit Graybox (`$0` Free Colab T4)
Open [`colab/Orbit_Mannequin_Colab.ipynb`](https://colab.research.google.com/github/blackai-dev/orbit-mannequin/blob/main/colab/Orbit_Mannequin_Colab.ipynb), switch runtime to **T4 GPU**, upload a single-person clip, pick your camera trajectory (`orbit_3d`, `three_quarter`, or `static_widescreen`), and download the `24.00fps` `17k+5` neutral-gray MP4 (~2.5-5 min on free T4). Want a different angle or focal length? Re-run Step 3 using the cached `.npz` without re-running MoCap.

### 2. Drop Into ComfyUI (Verified Drag-and-Drop UI Workflows)
Drag either UI-format workflow from [`workflows/`](workflows/) directly onto your ComfyUI canvas (round-trip tested on ComfyUI `0.49.1` with dynamic `ref_image_0` / `ref_video_0` autogrow wires intact; matching `*_api.json` files are included for `/prompt` automation):
- [`workflows/minimax_h3_fasth3_8step_vsa10_ref2va.json`](workflows/minimax_h3_fasth3_8step_vsa10_ref2va.json) : MiniMax H3 `FastH3 8-step + VSA 10%` Ref2VA generation (stock Qwen3VL encoder).
- [`workflows/relayvsr_x2_int8_1step.json`](workflows/relayvsr_x2_int8_1step.json) : 1-step `RelayVSR x2` INT8 upscaler (`5.29 GB` total, ~`22.6s` on RTX 4090) for turning `480p` Seedance 2.5 clips into sharp `1708x960`.

### 3. Optional: Install the AI Agent Skill
Using Claude Code, Cursor, Antigravity, or OpenClaw? Symlink or copy [`skills/orbit-mannequin/`](skills/orbit-mannequin/) into your agent's skills folder:

```bash
git clone https://github.com/blackai-dev/orbit-mannequin.git ~/projects/orbit-mannequin
ln -s ~/projects/orbit-mannequin/skills/orbit-mannequin ~/.claude/skills/orbit-mannequin
```

It ships with:
- [`SKILL.md`](skills/orbit-mannequin/SKILL.md) : end-to-end 3D orbit extraction & rendering procedure
- [`references/poetic-director.md`](skills/orbit-mannequin/references/poetic-director.md) : poetic cinema aesthetic baseline, 4-beat secondary physics (silk/snow/petals/blades), and 3-act multi-shot bookend assembly (`2.00:1` scope + `-16.8 LUFS`)
- [`references/adapters/minimax-h3.md`](skills/orbit-mannequin/references/adapters/minimax-h3.md) & [`references/adapters/seedance-25.md`](skills/orbit-mannequin/references/adapters/seedance-25.md) : engine-specific recipes and cost trade-offs
- [`references/pitfalls.md`](skills/orbit-mannequin/references/pitfalls.md) : real failure modes (`onnxruntime-gpu` CPU fallback, `24.00fps` `17k+5` drift, stock vs uncensored Qwen3VL bleed, late-orbit hand swaps)

---

<details>
<summary><strong>Local CLI & Repository Layout</strong></summary>

```text
orbit-mannequin/
├── colab/
│   └── Orbit_Mannequin_Colab.ipynb                    # Free T4 3-step notebook (zero SMPL-X)
├── scripts/
│   ├── gemx_single_runner.py                          # Single-person GEM-X + SOMA-X 30Hz extractor
│   ├── gemx_fp16_guard.py                             # FP16 autocast guard with automatic FP32 fallback
│   ├── gemx_to_blender.py                             # World-space motion -> 24fps 17k+5 Blender .npz
│   ├── blender_orbit_studio.py                        # 360° neutral matte-gray cyclorama + orbit camera + props
│   └── check_24fps_17k5.py                            # 24.00fps & 17k+5 grid validator
├── workflows/
│   ├── README.md
│   ├── minimax_h3_fasth3_8step_vsa10_ref2va.json      # Verified drag-and-drop ComfyUI UI graph
│   ├── minimax_h3_fasth3_8step_vsa10_ref2va_api.json  # Headless /prompt API format
│   ├── relayvsr_x2_int8_1step.json                    # Verified drag-and-drop ComfyUI UI graph
│   └── relayvsr_x2_int8_1step_api.json                # Headless /prompt API format
└── skills/orbit-mannequin/
    ├── SKILL.md
    └── references/
        ├── poetic-director.md
        ├── pitfalls.md
        └── adapters/
            ├── minimax-h3.md
            └── seedance-25.md
```

Run locally (CUDA GPU + Blender 4.2 CLI + ffmpeg required):

```bash
# 1. Extract 30 Hz world-space 3D motion (requires Megvii Apache-2.0 yolox_x_coco.onnx)
python3 scripts/gemx_single_runner.py \
  --video input.mp4 \
  --gemx-root /path/to/GEM-X \
  --detector-onnx /path/to/yolox_x_coco.onnx \
  --config /path/to/GEM-X/weights/cfg_static.yaml \
  --out out/clip_geom.npz

# 2. Export 24.00fps (17k+5) Blender .npz keeping all 77 SOMA joints
python3 scripts/gemx_to_blender.py \
  --geom out/clip_geom.npz --yaw-deg 0 --focal-mm 32 --out-fps 24 \
  --out out/clip_blender_24fps.npz

# 3. Render 0 -> +145 deg 3D orbit in Blender 4.2 Cycles CUDA (set PROP_MODE=sword to attach 3D sword)
SMPL_NPZ=out/clip_blender_24fps.npz OUT_DIR=out/frames \
RES_W=1280 RES_H=720 FPS=24 RENDER_SAMPLES=16 \
CAM_MODE=orbit_3d ORBIT_START_DEG=0 ORBIT_END_DEG=145 LENS_MM=32 PROP_MODE=none \
blender --background --python-exit-code 1 --python scripts/blender_orbit_studio.py

# 4. Encode bt709 MP4 and validate 24.00fps + 17k+5 compliance
ffmpeg -y -framerate 24 -i out/frames/frame_%04d.png \
  -vf "scale=flags=accurate_rnd+full_chroma_int+full_chroma_inp" \
  -an -c:v libx264 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -crf 16 -preset medium -movflags +faststart out/orbit_145_24fps.mp4

python3 scripts/check_24fps_17k5.py out/orbit_145_24fps.mp4
```

</details>

---

## Known Limits

We'd rather tell you where this breaks before you spend GPU time:

- **Single-person focus:** Built for one clear subject. Overlapping multi-person choreography is not supported out of the box.
- **Source camera stability:** Works best on static tripod or slow-moving source clips. Fast continuous 360° spins or heavy handheld shake can introduce world-space root jitter.
- **Asymmetrical props at extreme orbit angles:** Even with a 3D sword locked in the graybox, fast distilled video engines (like pure `FastH3 8-step`) can still swap prop handedness past ~`110°` (`f=165` in our showcase). Use Seedance 2.5 when strict prop handedness is non-negotiable.

---

## License Boundary

- **This repository's code is MIT-licensed.** Zero model weights are bundled in this repo (BYOW).
- **Zero SMPL / SMPL-X / MANO:** No SMPL family code, meshes, or gated registrations are used anywhere. Our detector path explicitly requires Apache-2.0 `yolox_x_coco.onnx` and bans non-commercial `yolox_humanart.onnx`.
- **Not a blanket commercial-use clearance:** Upstream weights downloaded at runtime remain governed by their own licenses, including the **NVIDIA Open Model License (GEM-X)**, **Meta SAM License**, **Meta DINOv3 License**, and **SOMA-X (Apache-2.0)**. Review [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) before any commercial deployment.
