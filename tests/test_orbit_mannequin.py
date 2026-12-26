"""Zero-GPU unit tests & license/workflow guards for orbit-mannequin."""
import ast
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_24fps_17k5 as chk  # noqa: E402
import gemx_fp16_guard as g  # noqa: E402
import gemx_to_blender as ad  # noqa: E402

TEXT_EXT = {".py", ".yaml", ".yml", ".json", ".sh", ".toml", ".cfg", ".ini", ".ipynb"}
WEIGHT_EXT = {".onnx", ".pt", ".pth", ".ckpt", ".npz", ".pkl", ".safetensors", ".bin", ".usda", ".usd", ".obj"}

BANNED = [
    (re.compile(r"yolox_humanart|human[-_ ]?art", re.I), "Human-Art detector/data is non-commercial"),
    (re.compile(r"^\s*(import|from)\s+[\w\s,.]*\bsmplx?\b", re.M), "SMPL/SMPL-X python loader is forbidden"),
    (re.compile(r"""import_module\(\s*['"]smplx?['"]""", re.I), "dynamic SMPL import is forbidden"),
    (re.compile(r"SMPL[XH]?_(NEUTRAL|MALE|FEMALE)|basicmodel_(m|f|neutral)|MANO_(LEFT|RIGHT)", re.I), "SMPL/MANO model files are forbidden"),
]


def _code_files():
    out = []
    for folder in (SCRIPTS, ROOT / "colab", ROOT / "workflows"):
        if folder.exists():
            out.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted(out)


# ---- License & weight hygiene guards
def test_no_banned_references_in_code_and_colab():
    hits = []
    for path in _code_files():
        if path.suffix.lower() not in TEXT_EXT:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for rx, why in BANNED:
            if rx.search(text):
                hits.append(f"{path.relative_to(ROOT)}: {why}")
    assert not hits, "\n".join(hits)


def test_no_weight_files_bundled():
    bad = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and p.suffix.lower() in WEIGHT_EXT
    ]
    assert not bad, bad


def test_no_smpl_family_imports_ast():
    for p in SCRIPTS.glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in ("smplx", "smpl", "smplh", "mano", "chumpy"), f"{p.name} imports {n}"


def test_blender_script_no_scipy_import():
    tree = ast.parse((SCRIPTS / "blender_orbit_studio.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] != "scipy"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "scipy"


def test_runner_asserts_no_smpl_loaded():
    src = (SCRIPTS / "gemx_single_runner.py").read_text(encoding="utf-8")
    assert "smplx_loaded" in src and "BANNED_MODULES" in src and 'raise RuntimeError("SMPL-family' in src


# ---- 17k+5 grid / 24fps resampling
@pytest.mark.parametrize("n,exp", [(4, 0), (5, 5), (21, 5), (22, 22), (175, 175), (209, 209), (210, 209), (288, 277)])
def test_grid_17k5(n, exp):
    assert ad.grid_17k5(n) == exp
    if exp:
        assert (exp - 5) % 17 == 0


def test_nearest_17k5_helper():
    assert chk.nearest_17k5(175) == 175
    assert chk.nearest_17k5(180) == 175
    assert chk.nearest_17k5(209) == 209


def test_resample_30_to_24_grid():
    arr = np.arange(360, dtype=np.float32)[:, None] * np.ones((1, 3), np.float32)
    out = ad.resample_time(arr)
    assert (len(out) - 5) % 17 == 0 and len(out) == 277
    assert out[0, 0] == 0.0
    np.testing.assert_allclose(out[:, 0], np.arange(len(out)) * 1.25, atol=1e-4)


def test_resample_no_grid_keeps_30hz():
    arr = np.zeros((100, 2, 3), np.float32)
    assert ad.resample_time(arr, 30.0, 30.0, snap_17k5=False) is arr


# ---- FP16 guard
def test_guard_falls_back_on_exception(caplog):
    def fast():
        raise RuntimeError("boom")
    with caplog.at_level(logging.WARNING, logger="gemx.fp16_guard"):
        out, used = g.guarded("t", fast, lambda: 42)
    assert (out, used) == (42, "fp32")
    assert any("FP32 fallback" in r.message and r.levelno == logging.WARNING for r in caplog.records)


def test_guard_falls_back_on_interface_change():
    def upstream(a, b):
        pass
    out, used = g.guarded("t", lambda: 1, lambda: 2, validate=lambda: g.validate_interface(upstream, ("a", "device")))
    assert (out, used) == (2, "fp32")


def test_guard_falls_back_on_nonfinite_and_probe():
    assert g.guarded("t", lambda: float("nan"), lambda: 0.0, finite_check=lambda r: r == r)[1] == "fp32"
    assert g.guarded("t", lambda: 1, lambda: 0, probe=lambda r: "too far")[1] == "fp32"


def test_guard_passes_when_healthy():
    out, used = g.guarded(
        "t", lambda: 7, lambda: 0,
        finite_check=lambda r: True, probe=lambda r: None,
        validate=lambda: g.validate_interface(lambda a, b: 0, ("a", "b")),
    )
    assert (out, used) == (7, "fp16")


def test_probe_slices():
    assert g.probe_slices(360) == [(0, 4), (178, 182), (356, 360)]
    assert g.probe_slices(3) == [(0, 3)]


# ---- Runner defaults + PadTopDetector
def test_runner_defaults_and_pad_top():
    import gemx_single_runner as r
    assert r.DEFAULTS["detector_device"] == "cuda"
    assert r.DEFAULTS["fp16"] is True and r.DEFAULTS["internal_fps"] == 30.0

    class D:
        def detect(self, img):
            return np.array([[10, 100, 50, 200]], np.float32), np.array([0.9])

    b, _ = r.PadTopDetector(D(), 0.08).detect(None)
    assert b[0, 1] == pytest.approx(92.0) and b[0, 3] == 200


# ---- ComfyUI UI workflow & Colab notebook integrity
def test_comfyui_ui_workflows_valid_and_wired():
    h3 = json.loads((ROOT / "workflows" / "minimax_h3_fasth3_8step_vsa10_ref2va.json").read_text(encoding="utf-8"))
    assert len(h3["nodes"]) == 18 and len(h3["links"]) == 22
    ref_node = next(n for n in h3["nodes"] if n["type"] == "MiniMaxH3ReferenceToVideo")
    wired = {inp["name"]: inp.get("link") for inp in ref_node["inputs"] if inp.get("link") is not None}
    assert "ref_images.ref_image_0" in wired and "ref_videos.ref_video_0" in wired

    vsr = json.loads((ROOT / "workflows" / "relayvsr_x2_int8_1step.json").read_text(encoding="utf-8"))
    assert len(vsr["nodes"]) == 7 and len(vsr["links"]) == 10


def test_colab_notebook_valid_json():
    nb = json.loads((ROOT / "colab" / "Orbit_Mannequin_Colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
