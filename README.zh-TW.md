<div align="center">

# orbit-mannequin

**你的參考片是用固定腳架拍的，但你的 AI 成片不該被腳架鎖死。**

把任何單人動作影片丟進免費 Google Colab T4（`$0`、免註冊 SMPL-X），直接轉成可自由 `0° -> +145°` 環繞運鏡的 3D 中性灰模母版，輸出原生鎖死 `24.00fps`（`17k+5` 幀數網格），直接餵給 **MiniMax H3** 或 **Seedance 2.5**。

[English](README.md) · [**▶ 開啟免費 Colab T4 工作坊**](https://colab.research.google.com/github/blackai-dev/orbit-mannequin/blob/main/colab/Orbit_Mannequin_Colab.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/orbit-mannequin/blob/main/colab/Orbit_Mannequin_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-16a34a?style=flat-square)](LICENSE)
[![Tests](https://github.com/blackai-dev/orbit-mannequin/actions/workflows/tests.yml/badge.svg)](https://github.com/blackai-dev/orbit-mannequin/actions/workflows/tests.yml)
[![Zero SMPL-X](https://img.shields.io/badge/SMPL--X-免註冊零依賴-2563eb?style=flat-square)](#授權邊界)
[![Weights: BYOW](https://img.shields.io/badge/Weights-BYOW%20不打包權重-475569?style=flat-square)](THIRD_PARTY_NOTICES.md)

<br>

![145度3D環繞灰模實測成果](assets/hero_orbit145_showcase.gif)

</div>

---

## 為什麼用真 3D 灰模，不拿 V2V 洗白模？

常見的 V2V 白模做法（像 `mannequin-master`）是拿原片逐幀請 AI 重畫成紅白石膏。這樣有兩個坑：你要花一次生成費先洗白模、再花一次錢出成片；更麻煩的是，原片是固定手機直拍，你的鏡頭就永遠被焊死在原機位上。

`orbit-mannequin` 直接走 3D 世界座標把這個限制拆掉：

1. **免費 Colab T4 解一次真 3D 骨架（`$0`，約 2.5 到 5 分鐘）：** 用 `NVIDIA GEM-X + SOMA-X`（完全不碰 SMPL / SMPL-X，不用去馬普所填表等審核），把動作存成一份可重複使用的 `.npz`。
2. **進 Blender 360° 攝影棚隨你換運鏡：** 把灰模放進無接縫中性灰圓棚（需要時還能直接把 3D 長劍掛在 SOMA77 右手上），要 `0° -> +145°` 環繞、3/4 側面還是固定機位，改個參數就能重出，不用重跑動捕。
3. **一次對齊 `24.00fps`＋`17k+5`：** 專為 MiniMax H3 與 Seedance 2.5 調校過的中性灰材質與幀率，避免動作拖拍、音畫飄移，也不會把紅藍人偶顏色染進你的場景。

---

## 實測案例：一段手機固定直拍 -> 145° 環繞運鏡 -> 雙世界、雙引擎對決

我們拿一段普通固定機位的舞劍手機直拍，在免費 Colab T4（`$0`）抽出 3D 骨架並掛上右手 3D 直劍，渲出一支 `1280x720 @ 24fps`（`175f`）的 `0° -> +145°` 環繞灰模。

接著把這支**完全相同的灰模**丟進兩套不同引擎、兩個完全不同的世界：

![145度環繞五時間點實測對比圖](assets/orbit145_comparison_grid.jpg)

| 下游影片引擎 | 解析度與做法 | 實測成本 | 表現亮點 | 實話缺點 |
| :--- | :--- | :--- | :--- | :--- |
| **Seedance 2.5 `480p` + ComfyUI `RelayVSR x2`** | `1708x960`（`$1.65` API + `$0.074` 1-step 兩倍升頻） | **`$1.72`** *（比原生 `720p` `$3.60` 省 52%）* | 一路繞到 `+145°`，身體朝向與右手持劍從頭鎖到尾，臉部與布料銳利無塑膠感。 | 單支成本仍比自架 H3 貴約 7 倍。 |
| **MiniMax H3（`FastH3 8-step + VSA 10%`）** | `1280x720` 自架於租用 RTX PRO 6000 Blackwell | **`$0.24`** *（便宜 7 倍）* | 宋代雪庭與北歐雨夜雙世界的 3D 建築視差景深非常誇張，CP 值極高。 | 純 FastH3 繞到背後收招時（`f=165`）出現了拿劍換手的 bug。 |

同一支 `$0` 灰模，鏡頭不被綁死。想拼 `$0.24` 視差爽感還是 `$1.72` 嚴格鎖手型，看你的鏡頭需求自己挑就好。

---

## 三步直接開跑

### 1. 免費 Colab T4 產出你的 3D 環繞灰模（`$0`）
打開 [`colab/Orbit_Mannequin_Colab.ipynb`](https://colab.research.google.com/github/blackai-dev/orbit-mannequin/blob/main/colab/Orbit_Mannequin_Colab.ipynb)，把執行階段切到 **T4 GPU**，依序按 Play：上傳單人短片、挑運鏡模式（`orbit_3d`、`three_quarter` 或 `static_widescreen`），大約 2.5 到 5 分鐘就會自動下載 `24.00fps` `17k+5` 中性灰模 MP4。想換角度或焦段，直接改 Step 3 下拉選單重跑就好，Step 2 的 3D `.npz` 已經快取好了。

### 2. 直接拖進 ComfyUI（已實測網頁拖拉即用）
[`workflows/`](workflows/) 裡放了我們在 ComfyUI `0.49.1` 前端實際匯出並完成往返驗證的 **UI 拖拉版工作流**（動態 `ref_image_0` / `ref_video_0` 插槽連線完整保留，不會像 API 格式那樣斷線；同時也附了 `*_api.json` 給自動化 `/prompt` 使用）：
- [`workflows/minimax_h3_fasth3_8step_vsa10_ref2va.json`](workflows/minimax_h3_fasth3_8step_vsa10_ref2va.json) ：MiniMax H3 `FastH3 8-step + VSA 10%` Ref2VA（堅持用官方原版 Qwen3VL encoder，不亂換 heretic 版才不會髒底）。
- [`workflows/relayvsr_x2_int8_1step.json`](workflows/relayvsr_x2_int8_1step.json) ：1-step `RelayVSR x2` INT8 兩倍升頻（總權重 `5.29 GB`，RTX 4090 跑完 169 幀只要 `22.6s`），專把 Seedance 2.5 `480p` 拉到銳利 `1708x960`。

### 3. 選配：裝成 AI Agent Skill
如果你平常在用 Claude Code、Cursor、Antigravity 或 OpenClaw，直接把 [`skills/orbit-mannequin/`](skills/orbit-mannequin/) 掛進你的 skills 資料夾：

```bash
git clone https://github.com/blackai-dev/orbit-mannequin.git ~/projects/orbit-mannequin
ln -s ~/projects/orbit-mannequin/skills/orbit-mannequin ~/.claude/skills/orbit-mannequin
```

裡面已經幫你整理好實戰踩坑紀錄與美學導演指南：
- [`SKILL.md`](skills/orbit-mannequin/SKILL.md) ：端到端 3D 環繞運鏡與渲染流程
- [`references/poetic-director.md`](skills/orbit-mannequin/references/poetic-director.md) ：唯美派電影感導演指南（宋畫雪庭／北歐雨夜美學、衣袖與飛雪四拍次級物理、三幕頭尾混剪 `2.00:1` 寬銀幕＋`-16.8 LUFS` 音訊）
- [`references/adapters/minimax-h3.md`](skills/orbit-mannequin/references/adapters/minimax-h3.md) 與 [`references/adapters/seedance-25.md`](skills/orbit-mannequin/references/adapters/seedance-25.md) ：雙引擎實測參數與省錢配方
- [`references/pitfalls.md`](skills/orbit-mannequin/references/pitfalls.md) ：真實翻車點整理（`onnxruntime-gpu` 靜默退回 CPU、`24.00fps` `17k+5` 音畫漂移、非原版 Qwen3VL 滲色、145° 換手 bug）

---

<details>
<summary><strong>本機 CLI 指令與目錄結構</strong></summary>

詳細本機 CLI 指令請對照英文版 [README.md](README.md) 的 `Local CLI & Repository Layout` 區塊；五支核心腳本都在 [`scripts/`](scripts/)，無任何個人路徑或私有依賴。

</details>

---

## 已知限制（先講清楚，免得白燒算力）

- **目前以單人為主：** 專攻單人清晰動作，多人重疊群舞目前不開箱支援。
- **原片鏡頭別晃太兇：** 固定腳架或慢速運鏡的原片效果最穩；極高速連續 360° 原地旋轉或劇烈手持晃動，3D 世界座標可能會出現根節點抖動。
- **大角度環繞下的單手道具：** 就算 3D 灰模把劍鎖死在右手，蒸餾過的快速模型（像純 `FastH3 8-step`）在繞到 `110°` 之後偶爾還是會把劍換手（上圖 `f=165` 就是真實案例）。道具拿哪隻手不能錯的鏡頭，建議直接走 Seedance 2.5 `480p` + `RelayVSR x2`。

---

## 授權邊界

- **本專案所有程式碼與工作流採 MIT 授權**，庫內**零打包任何模型權重**（BYOW）。
- **零 SMPL / SMPL-X / MANO：** 執行期主動阻擋載入 SMPL 系列模組，也不下載任何 SMPL 資產；人物偵測器強制使用 Apache-2.0 的 Megvii `yolox_x_coco.onnx`，禁用非商用的 `yolox_humanart.onnx`。
- **不亂宣稱「全面免費商用」：** 執行時由使用者自行從上游下載的權重仍受各原始條款規範（包含 **NVIDIA Open Model License (GEM-X)**、**Meta SAM License**、**Meta DINOv3 License** 與 **SOMA-X Apache-2.0**）。有商業專案需求前，請先詳閱 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
