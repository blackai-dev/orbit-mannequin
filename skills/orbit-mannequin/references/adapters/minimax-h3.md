# MiniMax H3 Adapter (Self-Hosted ComfyUI Ref2VA)

Battle-tested against controlled 16:9 `1280×720 @ 24fps` (`175f`) and 9:16 `736×1280 @ 24fps` (`209f` / `362f`) benchmarks.

## Proven Default Recipe (`workflows/minimax_h3_fasth3_8step_vsa10_ref2va_api.json`)

- **Model**: `fasth3_omniref_8step_pruned_int8_convrot.safetensors` (`8 steps`, `euler` / `simple`, `shift_video=12.0`, `shift_audio=3.0`).
- **Text Encoder**: **Stock** official ComfyUI Qwen3VL (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` on Blackwell or `int8_convrot` on Ampere/Ada). Never substitute uncensored/heretic text encoders for reference grounding—they cause background bleed and stiff hands.
- **Attention**: `ModelAttentionBackend("comfy kitchen attention")` + `BlockSparseAttention(selection="vsa", keep_percent=10.0)`.
- **Input Graybox Rules**:
  - Neutral matte gray clay (`albedo=0.43` body on `albedo=0.20` cyclorama). Saturated colors (cobalt/red) can bleed into outfits and backgrounds.
  - Native **24.00fps CFR** and valid **`17k+5` frame count** (`175f = 7.29s`, `192f = 8.00s`, `209f = 8.71s`, `362f = 15.08s`).
  - `VHS_LoadVideo`: `force_rate=0`, `format="None"`, `frame_load_cap=<exact 17k+5 frames>`.
  - **Faced vs Egg-Head**: Controlled A/B testing showed native SOMA faced geometry vs smoothed egg-head produces ~95% identical H3 outputs with zero mannequin face bleed, and keeping nose/brow geometry helps lock 90° head gaze.

## 8-Step FastH3 vs 4-Step AnyFlow 2.0 Crossover

- **5–9s drafts (`124f–209f`)**: `AnyFlow 2.0` 4-step (`dense`) is great for rapid composition tests (`~$0.19` on Blackwell), though fine facial detail is softer.
- **15s multi-shot (`362f`) or close-up faces/dialogue**: `FastH3` 8-step + `VSA 10%` beats 4-step on BOTH face sharpness and speed at 362f (dense attention scales quadratically).

## Known 145° Orbit Findings (Honest Benchmark Caveats)

- **Strength**: MiniMax H3 produces extraordinary **3D architectural parallax depth** during a 0°→145° orbit sweep at **`~$0.24` per 720p clip** (on rented RTX PRO 6000 Blackwell).
- **Weakness (Late-Orbit Hand-Swap Bug)**: When an orbit sweeps behind the character past ~110°–145° while holding an asymmetrical prop (e.g., a straight sword in the right hand), pure FastH3 can spontaneously swap the sword from the right hand to the left hand during the finale pose.
- **Camera-Motion LoRA (`Jojocodex/minimax-h3-Camera-Motion-lora @ 0.60`)**: Preserved right-hand sword handedness in our 145° test, at the trade-off of slightly looser final body facing relative to the graybox.
- **When you need 100% strict handedness + body facing lock**: Use **Seedance 2.5 (`480p`) + `RelayVSR x2`** (see `seedance-25.md`).
