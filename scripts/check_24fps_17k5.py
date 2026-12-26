#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check whether a video meets MiniMax H3 / Seedance 2.5 24.00fps + 17k+5 frame-grid rules."""
import argparse
import json
import subprocess
import sys


def nearest_17k5(n: int) -> int:
    if n < 5:
        return 5
    return 17 * ((n - 5) // 17) + 5


def probe(path: str) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt:format=duration",
            "-of",
            "json",
            path,
        ],
        text=True,
    )
    data = json.loads(raw)
    st = data["streams"][0]
    num, den = map(int, st["r_frame_rate"].split("/"))
    fps = num / den
    nb_frames = int(st.get("nb_frames") or 0)
    dur = float(data["format"]["duration"])
    if nb_frames == 0:
        nb_frames = int(round(dur * fps))
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": fps,
        "nb_frames": nb_frames,
        "duration": dur,
        "pix_fmt": st.get("pix_fmt"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", help="Path to MP4/MOV file to validate")
    a = ap.parse_args()
    info = probe(a.video)
    fps_ok = abs(info["fps"] - 24.0) < 0.01
    grid_ok = info["nb_frames"] >= 5 and (info["nb_frames"] - 5) % 17 == 0
    rec = nearest_17k5(info["nb_frames"])
    print(
        f"File: {a.video}\n"
        f"  Resolution : {info['width']}x{info['height']} ({info['pix_fmt']})\n"
        f"  Frame rate : {info['fps']:.4f} fps [{'OK' if fps_ok else 'FAIL -> resample to exact 24.00fps'}]\n"
        f"  Frames     : {info['nb_frames']} ({info['duration']:.3f}s) "
        f"[{'OK (17k+5)' if grid_ok else f'WARN -> nearest valid 17k+5 is {rec}f ({rec/24:.3f}s)'}]"
    )
    sys.exit(0 if (fps_ok and grid_ok) else 1)


if __name__ == "__main__":
    main()
