# Battle-Tested Pitfalls & Fixes

Real bugs we hit building `orbit-mannequin`, MiniMax H3 Ref2VA, and Seedance 2.5 pipelines—and how to avoid every single one.

## 1. GEM-X & Colab T4 Setup

- **`onnxruntime-gpu` silently falls back to CPU after `pip install -e '.[video]'`**:
  GEM-X's install pulls CPU `onnxruntime`, which overrides GPU providers and slows YOLOX detection 10×. Always run `pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu` **after** installing GEM-X, and add PyTorch's bundled `nvidia/*/lib` directories to `LD_LIBRARY_PATH`.
- **Relative config path crash when patching `body_video_native77.yaml`**:
  Always write your patched `cfg_static.yaml` **inside** `GEM-X/weights/` (not `/tmp/`), because GEM-X resolves checkpoint paths relative to the config file directory.
- **Blender 4.2 embedded Python has no `scipy`**:
  Never import `scipy` inside Blender render scripts. `scripts/blender_orbit_studio.py` uses a pure-NumPy 1D Gaussian smoother (`_gauss1d`).
- **OptiX kernel compile stall on Colab T4 / A100**:
  T4/A100 GPUs lack desktop RT cores or stall compiling OptiX kernels in headless Blender. Always force `CUDA` (`configure_cuda_gpu`) + `OPENIMAGEDENOISE`.
- **Banned `yolox_humanart.onnx`**:
  GEM-X defaults to `yolox_humanart.onnx` (Human-Art is non-commercial). Always pass Apache-2.0 Megvii `yolox_x_coco.onnx`.

## 2. Frame-Rate & Sync Traps

- **0.8× slow-motion or progressive audio/lip-sync drift after 4 seconds**:
  MiniMax H3 is strictly native **24.00fps** on a **`17k+5` frame grid** (`175, 192, 209, 362`). Feeding a 30fps graybox or exporting `VHS_VideoCombine` at `25fps` / `23.976fps` looks fine at 2–3s and drifts noticeably by 7–8s. Always run `python3 scripts/check_24fps_17k5.py` before upload.
- **Do NOT resample GEM-X input to 24fps before extraction**:
  GEM-X's internal Contact/IK solver requires **30 Hz**. Keep extraction at 30 Hz (`gemx_single_runner.py`), then resample to `24.00fps` + `17k+5` only at export (`gemx_to_blender.py`).

## 3. Downstream Video Engine Artifacts

- **Green-screen / compositing bleed or stiff hands in MiniMax H3**:
  Check two things immediately: (a) make sure you are using the **stock** official ComfyUI Qwen3VL text encoder (not an uncensored/heretic swap), and (b) keep your 3D mannequin neutral matte gray (`albedo=0.43`) rather than bright saturated red/blue.
- **MiniMax H3 `AddGuide(frame_idx=0)` snap-back freeze**:
  Do not attach a duplicate frame-0 `AddGuide` on top of `MiniMaxH3ReferenceToVideo`—it acts like a magnet that freezes early motion.
- **Fast choreography turning mushy**:
  Slow fast source clips down by ~15–25% before extraction/generation (gives H3's 5-frame temporal latent grid more samples per turn), then speed the final render back up in post.
- **Late-orbit weapon hand-swap (`110°–145°`)**:
  In pure FastH3, asymmetrical handheld props (like a single-handed sword) can teleport to the opposite hand when the camera orbits behind the back. Verify the finale frames; switch to `Seedance 2.5 480p + RelayVSR x2` (`$1.72`) when strict prop handedness is mission-critical.
- **Color shift on frame-by-frame ffmpeg processing**:
  Always tag `bt709` and use `-vf "scale=flags=accurate_rnd+full_chroma_int+full_chroma_inp"` when re-encoding frames to avoid subtle ~1–1.5 luma darkening.
