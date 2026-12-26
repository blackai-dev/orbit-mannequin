# Third-Party Notices & License Boundary

All source code, notebooks, agent skills, and ComfyUI workflow JSONs in `orbit-mannequin` are released under the **MIT License** (see [LICENSE](LICENSE)).

**Zero model weights or third-party binaries are bundled or redistributed in this repository (Bring Your Own Weights / BYOW).** Users download upstream weights directly from their official sources at runtime (e.g., on Google Colab or local GPU) and are responsible for complying with each upstream license.

## Zero SMPL / SMPL-X / MANO Guarantee

`scripts/gemx_single_runner.py` explicitly blocks importing `smpl`, `smplx`, `smplh`, `mano`, or `chumpy` at runtime, and our setup never downloads the `SMPL/`, `SMPLX/`, or `MANO/` subfolders from SOMA-X. You do **not** need to register for or supply `SMPLX_NEUTRAL.npz`.

## Commercial-Use Transparency

**We do NOT claim "100% Commercial-Free" for the full end-to-end pipeline.** While none of the runtime components used below contain a Non-Commercial (NC) clause, upstream foundation weights carry platform-specific obligations (revocable/updatable terms, attribution, and indemnity clauses) and one upstream training-data question (`vitpose77-dinov3-huge-metrosim`) remains open. Review the exact upstream licenses below before commercial deployment.

## Runtime Components Downloaded by User

| Component | Source | Upstream License | Notes |
|---|---|---|---|
| **NVlabs GEM-X** (code) | `github.com/NVlabs/GEM-X` | Apache-2.0 (+ OpenMDW-1.1 / MIT / BSD-3 per-file) | See upstream `ATTRIBUTIONS.md` |
| **NVIDIA GEM-X checkpoints** (`body_s240000`, `vitpose.pth`, `motion_native77`) | `huggingface.co/nvidia/GEM-X` | NVIDIA Open Model License (OML) | Licensed by NVIDIA Corporation under the NVIDIA Open Model License. Outputs are not Derivative Models; verify OML obligations for commercial use. |
| **Meta SAM 3D Body** (parent init of GEM-X body/pose ckpts) | `github.com/facebookresearch/sam-3d-body` | SAM License (2025-11-19) | Applies per upstream GEM-X maintainer confirmation; cite in published research. |
| **Meta DINOv3** (vision backbone) | `github.com/facebookresearch/dinov3` | DINOv3 License (2025-08-19) | See upstream `LICENSE.md`. |
| **NVlabs SOMA-X** (`v0.3.3`: `SOMA_neutral.npz`, rig, correctives) | `huggingface.co/nvidia/SOMA-X` | Apache-2.0 | Cite SOMA (`arXiv:2603.16858`). No SMPL/SMPL-X/MANO assets fetched. |
| **Megvii YOLOX-X COCO** (`yolox_x.onnx`) | `github.com/Megvii-BaseDetection/YOLOX` | Apache-2.0 (COCO annotations CC BY 4.0) | **Required detector.** Do **NOT** substitute GEM-X's default `yolox_humanart.onnx` (Human-Art is non-commercial). |
| **Blender 4.2 LTS** | `blender.org` | GPL-3.0 | Invoked strictly as an external headless CLI process; not bundled or linked. |
| **Comfy-Org RelayVSR** (optional 2x upscaler workflow) | `huggingface.co/Comfy-Org/RelayVSR` | See upstream HuggingFace model card | Used only if you run `workflows/relayvsr_x2_int8_1step_api.json`. |
| **MiniMax H3 / FastH3** (optional downstream video engine) | Official MiniMax / ComfyUI repos | See upstream MiniMax H3 license | Downstream video generator; independent of 3D graybox extraction. |
