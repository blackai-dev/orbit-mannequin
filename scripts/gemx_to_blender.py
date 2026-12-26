#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert GEM-X (SOMA77) 30 Hz world-space geometry into a Blender-ready 24.00fps (17k+5) .npz.

Preserves all 77 SOMA joints so Blender can run 3D orbit cameras and optional hand/prop attachments.
"""
import argparse
import json
import math
import numpy as np


def _gauss1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-6 or len(arr) <= 1:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (xs / sigma) ** 2)
    ker /= ker.sum()
    padded = np.pad(arr.astype(np.float64), (rad, rad), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for k_i, w in enumerate(ker):
        out += w * padded[k_i : k_i + len(arr)]
    return out.astype(arr.dtype)

FRONT_YAW_DEG = 180.0
SRC_FPS = 30.0
DEFAULT_OUT_FPS = 24.0


def grid_17k5(n_frames: int) -> int:
    return 0 if n_frames < 5 else 17 * ((n_frames - 5) // 17) + 5


def resample_time(arr: np.ndarray, src_fps: float = SRC_FPS, out_fps: float = DEFAULT_OUT_FPS, snap_17k5: bool = True) -> np.ndarray:
    T = len(arr)
    n = int(np.floor((T - 1) * out_fps / src_fps + 1e-6)) + 1
    if snap_17k5:
        n = grid_17k5(n) or n
    if abs(out_fps - src_fps) < 1e-9 and n == T:
        return arr
    t = np.arange(n) * (src_fps / out_fps)
    i0 = np.minimum(np.floor(t).astype(int), T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (t - i0).astype(np.float32).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (arr[i0] * (1.0 - w) + arr[i1] * w).astype(arr.dtype)


def convert(verts_y: np.ndarray, joints_y: np.ndarray, conf=None, floor_sigma: float = 3.0, yaw_deg: float = FRONT_YAW_DEG):
    # Y-up (x, y, z) -> Blender Z-up (x, -z, y): det = +1 (right-handed preserved)
    v = np.stack([verts_y[..., 0], -verts_y[..., 2], verts_y[..., 1]], -1).astype(np.float32)
    j = np.stack([joints_y[..., 0], -joints_y[..., 2], joints_y[..., 1]], -1).astype(np.float32)
    if yaw_deg:
        c, s_ = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        R = np.array([[c, -s_], [s_, c]], np.float32)
        v[..., :2] = v[..., :2] @ R.T
        j[..., :2] = j[..., :2] @ R.T
    min_z = v[:, :, 2].min(1)
    if conf is not None and (conf[:, :4].max(1) > 0.5).sum() >= 10:
        contact = conf[:, :4].max(1) > 0.5
    else:
        contact = np.ones(len(v), bool)
    floor = float(np.median(min_z[contact]))
    resid = np.where(contact, min_z - floor, np.nan)
    idx = np.arange(len(v))
    ok = ~np.isnan(resid)
    resid = np.interp(idx, idx[ok], resid[ok])
    dz = _gauss1d(np.clip(resid, -0.15, 0.15), floor_sigma)
    off = (floor + dz).astype(np.float32)
    v[:, :, 2] -= off[:, None]
    j[:, :, 2] -= off[:, None]
    return v, j, float(floor)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geom", required=True, help="Input *_geom.npz from gemx_single_runner.py")
    ap.add_argument("--prefix", default="postprocessed", choices=["postprocessed", "raw"])
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="0 = front-facing (-Y)")
    ap.add_argument("--focal-mm", type=float, default=35.0)
    ap.add_argument("--out-fps", type=float, default=DEFAULT_OUT_FPS)
    ap.add_argument("--no-grid", action="store_true", help="Disable 17k+5 frame snapping")
    ap.add_argument("--src-fps", type=float, default=SRC_FPS)
    ap.add_argument("--out", required=True, help="Output Blender .npz path")
    a = ap.parse_args()

    yaw = FRONT_YAW_DEG + float(a.yaw_deg)
    d = np.load(a.geom)
    conf = d["static_conf"] if "static_conf" in d.files else None
    v, j, floor = convert(d[f"{a.prefix}_global_verts"], d[f"{a.prefix}_global_joints"], conf, yaw_deg=yaw)
    n_src = len(v)
    v = resample_time(v, a.src_fps, a.out_fps, not a.no_grid)
    j = resample_time(j, a.src_fps, a.out_fps, not a.no_grid)
    meta = {
        "model": "GEM-X SOMA77 (18056 verts, 77 joints)",
        "prefix": a.prefix,
        "floor_y": floor,
        "view_yaw_deg": a.yaw_deg,
        "focal_mm": a.focal_mm,
        "src_fps": a.src_fps,
        "out_fps": a.out_fps,
        "src_frames": n_src,
        "out_frames": len(v),
        "grid_17k5": (not a.no_grid),
    }
    np.savez_compressed(
        a.out,
        verts=v,
        joints=j,
        faces=d["faces"].astype(np.int32),
        root_traj=j[:, 0, :].astype(np.float32),
        fps=np.array([a.out_fps], np.float32),
        focal_mm=np.array([a.focal_mm], np.float32),
        meta_json=np.array([json.dumps(meta)]),
    )
    print(
        f"saved {a.out}: verts={v.shape} joints={j.shape} src={n_src} out_fps={a.out_fps:g} "
        f"floor={floor:.3f} zmax={v[:, :, 2].max():.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
