---
name: orbit-mannequin
description: Turn any static single-person video clip into a camera-free 3D mannequin motion master (0->145 deg orbit, 3/4, or static; optional 3D sword prop) at exact 24.00fps + 17k+5 frame grid for MiniMax H3 and Seedance 2.5 — zero SMPL-X registration, runs on free Google Colab T4.
---

# Orbit-Mannequin Agent Skill

Use this skill when the user wants to extract clean 3D human motion from a video clip, **change the camera angle or add a cinematic 3D orbit** (without being trapped by the source video's camera), and feed the resulting matte-gray 3D mannequin into **MiniMax H3** or **Seedance 2.5**.

## Core Principle (3D-First vs V2V-First)

- V2V white-model tools repaint the original frames, so your camera is permanently locked to the source footage and you pay twice for generation.
- `orbit-mannequin` extracts true world-space 3D geometry once (`NVIDIA GEM-X + SOMA77`, zero SMPL-X) into a reusable `.npz`, then renders any camera trajectory (`orbit_3d`, `three_quarter`, `static_widescreen`) and optional 3D props inside a 360° matte cyclorama in Blender 4.2 Cycles.

## Workflow (4 Steps)

1. **Prep Source Clip (30fps input, clean framing)**
   - GEM-X's internal Contact/IK clock runs strictly at **30 Hz** (`normalize_video` converts automatically).
   - Keep clips under ~15s (`<=450` frames) for free Colab T4 RAM (`6 GB` frame decode guard).
   - Best results: single person, static or slow-moving source camera, full or 3/4 body visible.

2. **Extract World-Space 3D Motion (Zero SMPL-X)**
   - Always use Apache-2.0 Megvii `yolox_x_coco.onnx` as `--detector-onnx`. **Never** use GEM-X's default `yolox_humanart.onnx` (non-commercial).
   - Patch `body_video_native77.yaml` to `mode: static` for fixed-camera source clips (saves `camera_motion` failures) and save the patched yaml inside `GEM-X/weights/` so relative paths resolve.
   - Run:
     ```bash
     python3 scripts/gemx_single_runner.py \
       --video input.mp4 \
       --gemx-root /content/GEM-X \
       --detector-onnx /content/yolox_x_coco.onnx \
       --config /content/GEM-X/weights/cfg_static.yaml \
       --out out/clip_geom.npz
     ```

3. **Resample to Exact `24.00fps` + `17k+5` Grid & Render 3D Camera Orbit**
   - Convert Y-up to Blender Z-up, lock floor contact, preserve all 77 SOMA joints, and snap to `24.00fps` + `17k+5` (`175f`, `192f`, `209f`, `362f`):
     ```bash
     python3 scripts/gemx_to_blender.py \
       --geom out/clip_geom.npz \
       --yaw-deg 0 --focal-mm 32 --out-fps 24 \
       --out out/clip_blender_24fps.npz
     ```
   - Render in Blender 4.2 Cycles CUDA (`CAM_MODE=orbit_3d` default `0 -> +145 deg`, `PROP_MODE=none|sword`):
     ```bash
     SMPL_NPZ=out/clip_blender_24fps.npz \
     OUT_DIR=out/frames_orbit \
     RES_W=1280 RES_H=720 FPS=24 RENDER_SAMPLES=16 \
     CAM_MODE=orbit_3d ORBIT_START_DEG=0 ORBIT_END_DEG=145 LENS_MM=32 \
     PROP_MODE=none \
     blender --background --python-exit-code 1 --python scripts/blender_orbit_studio.py
     ```
   - Encode MP4 (`bt709` accurate color) and validate with `python3 scripts/check_24fps_17k5.py out/orbit.mp4`.

4. **Send to Downstream Video Engine**
   - For **MiniMax H3** (self-hosted ComfyUI `$0.24` / clip): read `references/adapters/minimax-h3.md`.
   - For **Seedance 2.5 / 2.6 + RelayVSR x2** (`$1.72` / clip, strongest 3D handedness & orbit pose lock): read `references/adapters/seedance-25.md`.
   - For **Poetic Cinema Prompting, 4-Beat Secondary Physics & Multi-Shot Bookend Assembly** (Song Dynasty ink-painting / Nordic rain aesthetics, silk & snow lag physics, `2.00:1` Univisium scope, `fps=24,settb=1/24` `xfade` finishing): read `references/poetic-director.md`.
   - Before debugging artifacts, check `references/pitfalls.md`.

## Guardrails

- Never claim "100% Commercial-Free" for the full pipeline; always point users to `THIRD_PARTY_NOTICES.md`.
- Never load or download SMPL / SMPL-X / MANO weights.
- Never omit `check_24fps_17k5.py` validation before feeding a graybox into MiniMax H3.
