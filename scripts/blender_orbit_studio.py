#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Orbit-Mannequin Blender 4.2 Cycles CUDA Studio Renderer.

Renders a GEM-X SOMA77 3D mannequin inside a seamless 360-degree studio cyclorama
with calibrated neutral matte clay shading (0.43 body / 0.20 cyclorama) for MiniMax H3
and Seedance 2.5 Ref2V pipelines.

Camera modes (CAM_MODE):
  - orbit_3d           : smooth cosine ease-in-out world-space orbit (ORBIT_START_DEG -> ORBIT_END_DEG, default 0 -> +145)
  - three_quarter      : fixed studio 3/4 camera at STATIC_YAW_DEG (default +35 deg)
  - static_widescreen  : fixed front camera auto-fitted to full motion bounding box

Prop modes (PROP_MODE):
  - none               : empty-handed 3D mannequin (default)
  - sword              : attaches a 3D straight sword to SOMA77 right-hand joints (with 14cm body clearance + SO(3) smoothing)
"""
import math
import os
import time
import numpy as np

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector


def _gauss1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy 1D Gaussian filter along axis=0 (no scipy required in Blender's embedded Python)."""
    if sigma <= 1e-6 or len(arr) <= 1:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (xs / sigma) ** 2)
    ker /= ker.sum()
    pad_w = [(rad, rad)] + [(0, 0)] * (arr.ndim - 1)
    padded = np.pad(arr.astype(np.float64), pad_w, mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for k_i, w in enumerate(ker):
        out += w * padded[k_i : k_i + len(arr)]
    return out.astype(arr.dtype)


SMPL_NPZ = os.environ.get("SMPL_NPZ", "/content/out/clip_blender_24fps.npz")
OUT_DIR = os.environ.get("OUT_DIR", "/content/out/frames")
RES_W = int(os.environ.get("RES_W", "1280"))
RES_H = int(os.environ.get("RES_H", "720"))
FPS = int(os.environ.get("FPS", "24"))
RENDER_SAMPLES = int(os.environ.get("RENDER_SAMPLES", "16"))
CAM_MODE = os.environ.get("CAM_MODE", "orbit_3d")  # orbit_3d | three_quarter | static_widescreen
ORBIT_START_DEG = float(os.environ.get("ORBIT_START_DEG", "0.0"))
ORBIT_END_DEG = float(os.environ.get("ORBIT_END_DEG", "145.0"))
STATIC_YAW_DEG = float(os.environ.get("STATIC_YAW_DEG", "35.0"))
LENS_MM = float(os.environ.get("LENS_MM", "32.0" if CAM_MODE == "orbit_3d" else "35.0"))
PROP_MODE = os.environ.get("PROP_MODE", "none").strip().lower()  # none | sword
SWORD_TILT_DEG = float(os.environ.get("SWORD_TILT_DEG", "30.0"))
ONLY_FRAMES = os.environ.get("ONLY_FRAMES", "").strip()

# Verified SOMA77 Right Arm + Hand joint indices
IDX_HIPS = 0
IDX_R_ELBOW = 41
IDX_R_WRIST = 42
IDX_R_INDEX_MCP = 48
IDX_R_MIDDLE_MCP = 53
IDX_R_PINKY_MCP = 63


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return (v / n).astype(np.float32)


def configure_cuda_gpu(scene) -> str:
    """Prefer CUDA (avoids OptiX kernel stalls on T4 / A100 GPUs without RT cores)."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    active = "CPU"
    try:
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        found = False
        for d in prefs.devices:
            if d.type == "CUDA":
                d.use = True
                found = True
            else:
                d.use = False
        if found:
            active = "CUDA"
    except Exception as exc:
        print(f"[OrbitStudio] CUDA init warning: {exc}", flush=True)

    scene.cycles.device = "GPU" if active == "CUDA" else "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.use_persistent_data = True
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = (active == "CUDA")
    if hasattr(scene.cycles, "denoising_prefilter"):
        try:
            scene.cycles.denoising_prefilter = "FAST"
        except Exception:
            pass
    return active


def make_matte_clay_mat(name: str, albedo: float, roughness: float = 0.72, specular: float = 0.20, ao_strength: float = 0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0

    if ao_strength > 0.0:
        ao = nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 4
        ao.inputs["Distance"].default_value = 0.20
        ao.inputs["Color"].default_value = (albedo, albedo, albedo, 1.0)
        ao_pow = nodes.new("ShaderNodeMath")
        ao_pow.operation = "POWER"
        ao_pow.inputs[1].default_value = 1.50
        links.new(ao.outputs["AO"], ao_pow.inputs[0])
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = ao_strength
        mix.inputs["A"].default_value = (albedo, albedo, albedo, 1.0)
        links.new(ao_pow.outputs["Value"], mix.inputs["B"])
        links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (albedo, albedo, albedo, 1.0)
    return mat


def make_cyclorama_floor_mat(albedo: float = 0.20):
    """Dark neutral matte floor with subtle perspective grid lines for foot grounding & 3D orbit depth cues."""
    mat = bpy.data.materials.new("CycloramaFloorMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.84
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.06
    tex_coord = nodes.new("ShaderNodeTexCoord")
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.5
    brick.inputs["Mortar Size"].default_value = 0.012
    brick.inputs["Mortar Smooth"].default_value = 0.10
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Color1"].default_value = (albedo, albedo, albedo, 1.0)
    brick.inputs["Color2"].default_value = (albedo, albedo, albedo, 1.0)
    line_c = max(0.08, albedo - 0.07)
    brick.inputs["Mortar"].default_value = (line_c, line_c, line_c, 1.0)
    links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])
    links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_360_cyclorama(cx: float, cy: float, radius: float = 12.0, wall_h: float = 10.0, cove_r: float = 1.5):
    """Build a seamless 360-degree cylindrical cyclorama (R=12m) so 3D camera orbits never clip a flat wall."""
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=radius, fill_type="NGON", location=(cx, cy, 0.0))
    floor = bpy.context.active_object
    floor.name = "CycloramaFloor"
    floor.data.materials.append(make_cyclorama_floor_mat(0.20))

    n_seg = 96
    cove_steps = 8
    profile = []
    for k in range(cove_steps + 1):
        ang = (math.pi / 2.0) * (k / cove_steps)
        r = (radius - cove_r) + cove_r * math.sin(ang)
        z = cove_r * (1.0 - math.cos(ang))
        profile.append((r, z))
    profile.append((radius, wall_h))

    verts, faces = [], []
    n_p = len(profile)
    for s in range(n_seg):
        theta = 2.0 * math.pi * s / n_seg
        ct, st = math.cos(theta), math.sin(theta)
        for r, z in profile:
            verts.append((cx + r * ct, cy + r * st, z))
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        for p in range(n_p - 1):
            v00 = s * n_p + p
            v01 = s * n_p + p + 1
            v11 = sn * n_p + p + 1
            v10 = sn * n_p + p
            faces.append((v00, v10, v11, v01))

    mesh = bpy.data.meshes.new("CycloramaWallMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    wall = bpy.data.objects.new("CycloramaWall", mesh)
    bpy.context.collection.objects.link(wall)
    wall.data.materials.append(make_matte_clay_mat("CycloramaWallMat", albedo=0.20, roughness=0.92, specular=0.04, ao_strength=0.0))


def create_straight_sword(mat_blade, mat_guard, mat_grip):
    """Build a diamond-section double-edged straight sword along +Y from grip (y=0) to tip (y=0.99m)."""
    root = bpy.data.objects.new("StraightSword_Root", None)
    bpy.context.collection.objects.link(root)

    verts, faces = [], []
    sections = [
        (0.06, 0.029, 0.0085),
        (0.28, 0.025, 0.0075),
        (0.55, 0.020, 0.0062),
        (0.80, 0.014, 0.0048),
        (0.92, 0.008, 0.0032),
    ]
    for y, hw, ht in sections:
        verts.extend([
            (hw, y, 0.0),
            (0.0, y, ht),
            (-hw, y, 0.0),
            (0.0, y, -ht),
        ])
    tip_idx = len(verts)
    verts.append((0.0, 0.99, 0.0))

    n_sec = len(sections)
    for s in range(n_sec - 1):
        b0, b1 = s * 4, (s + 1) * 4
        for k in range(4):
            kn = (k + 1) % 4
            faces.append((b0 + k, b0 + kn, b1 + kn, b1 + k))
    faces.append((0, 3, 2, 1))
    bt = (n_sec - 1) * 4
    for k in range(4):
        kn = (k + 1) % 4
        faces.append((bt + k, bt + kn, tip_idx))

    mesh = bpy.data.meshes.new("SwordBladeMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    blade = bpy.data.objects.new("SwordBlade", mesh)
    bpy.context.collection.objects.link(blade)
    blade.data.materials.append(mat_blade)
    blade.parent = root

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.072, 0.0))
    guard = bpy.context.active_object
    guard.name = "SwordGuard"
    guard.scale = (0.115, 0.026, 0.032)
    bpy.ops.object.transform_apply(scale=True)
    guard.data.materials.append(mat_guard)
    guard.parent = root

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.017, depth=0.190, location=(0.0, -0.030, 0.0))
    grip = bpy.context.active_object
    grip.name = "SwordGrip"
    grip.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    bpy.ops.object.transform_apply(rotation=True)
    grip.data.materials.append(mat_grip)
    grip.parent = root

    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.021, location=(0.0, -0.130, 0.0))
    pommel = bpy.context.active_object
    pommel.name = "SwordPommel"
    pommel.data.materials.append(mat_guard)
    pommel.parent = root
    return root


def compute_sword_transforms(verts_seq: np.ndarray, joints_seq: np.ndarray, tilt_deg: float = 30.0):
    """Per-frame right-hand sword transforms with occlusion fallback, 14cm body clearance, SO(3) smoothing & floor clamp."""
    T = len(joints_seq)
    theta = math.radians(tilt_deg)
    ct, st = math.cos(theta), math.sin(theta)

    grips = np.zeros((T, 3), dtype=np.float32)
    quats = np.zeros((T, 4), dtype=np.float64)
    prev_q = None

    for t in range(T):
        j_elb = joints_seq[t, IDX_R_ELBOW]
        j_wri = joints_seq[t, IDX_R_WRIST]
        j_idx = joints_seq[t, IDX_R_INDEX_MCP]
        j_mid = joints_seq[t, IDX_R_MIDDLE_MCP]
        j_pnk = joints_seq[t, IDX_R_PINKY_MCP]

        forearm = _unit(j_wri - j_elb)
        u_raw = j_mid - j_wri
        u = _unit(u_raw) if np.linalg.norm(u_raw) > 0.025 else forearm

        w_raw = j_idx - j_pnk
        span = float(np.linalg.norm(w_raw))
        alpha = float(np.clip((span - 0.025) / 0.020, 0.0, 1.0))

        if span > 1e-4:
            w_unit = _unit(w_raw)
            palm_in = _unit(np.cross(w_unit, u))
            w_ortho = w_unit - float(np.dot(w_unit, u)) * u
            w_ortho = _unit(w_ortho) if np.linalg.norm(w_ortho) > 1e-4 else w_unit
            bdir_hand = _unit(ct * w_ortho + st * u)
            grip_hand = 0.5 * (j_idx + j_pnk) + 0.015 * palm_in
        else:
            palm_in = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            bdir_hand = forearm
            grip_hand = j_wri + 0.075 * forearm

        grip_fb = j_wri + 0.075 * forearm
        grip = alpha * grip_hand + (1.0 - alpha) * grip_fb
        bdir = _unit(alpha * bdir_hand + (1.0 - alpha) * forearm)

        bv = verts_seq[t]
        bv_body = bv[np.linalg.norm(bv - grip[None, :], axis=1) > 0.24]
        if len(bv_body) > 0:
            for _ in range(8):
                pts = grip[None, :] + np.linspace(0.16, 0.95, 10)[:, None] * bdir[None, :]
                dmat = np.linalg.norm(pts[:, None, :] - bv_body[None, :, :], axis=2)
                mi = np.unravel_index(np.argmin(dmat), dmat.shape)
                if float(dmat[mi]) >= 0.14:
                    break
                push = pts[mi[0]] - bv_body[mi[1]]
                if np.linalg.norm(push) < 1e-4:
                    push = grip - joints_seq[t, IDX_HIPS]
                bdir = _unit(bdir + 0.12 * _unit(push))

        if grip[2] + 0.99 * bdir[2] < 0.06:
            bdir[2] = (0.06 - grip[2]) / 0.99
            bdir = _unit(bdir)

        y_ax = bdir
        z_cand = palm_in - float(np.dot(palm_in, y_ax)) * y_ax
        if np.linalg.norm(z_cand) < 1e-4:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(y_ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            z_cand = ref - float(np.dot(ref, y_ax)) * y_ax
        z_ax = _unit(z_cand)
        x_ax = _unit(np.cross(y_ax, z_ax))

        R_mat = Matrix((x_ax.tolist(), y_ax.tolist(), z_ax.tolist())).transposed()
        q = R_mat.to_quaternion()

        if prev_q is not None:
            if q.dot(prev_q) < 0.0:
                q = -q
            if alpha < 1.0:
                q = prev_q.slerp(q, max(0.25, alpha))
        prev_q = q.copy()
        grips[t] = grip
        quats[t] = [q.w, q.x, q.y, q.z]

    grips_s = _gauss1d(grips, sigma=0.8).astype(np.float32)
    quats_s = _gauss1d(quats, sigma=0.9)
    quats_s /= np.maximum(np.linalg.norm(quats_s, axis=1, keepdims=True), 1e-8)

    mats = []
    tips = np.zeros((T, 3), dtype=np.float32)
    for t in range(T):
        q = Quaternion(quats_s[t].tolist()).normalized()
        R3 = q.to_matrix()
        y_vec = np.array([R3[0][1], R3[1][1], R3[2][1]], dtype=np.float32)
        g = grips_s[t].copy()
        if g[2] + 0.99 * y_vec[2] < 0.05:
            g[2] += (0.05 - (g[2] + 0.99 * y_vec[2]))
        M4 = R3.to_4x4()
        M4.translation = Vector(g.tolist())
        mats.append(M4)
        tips[t] = g + 0.99 * y_vec
    return mats, grips_s, tips


def build_lights(cx: float, cy: float):
    world = bpy.data.worlds.new("OrbitStudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.14, 0.14, 0.15, 1.0)
    bg.inputs["Strength"].default_value = 0.28

    def _add_area(name, loc, target, energy, size, spread_deg=85.0):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = (1.0, 1.0, 1.0)
        if hasattr(ld, "spread"):
            ld.spread = math.radians(spread_deg)
        lo = bpy.data.objects.new(name=name, object_data=ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lo

    aim = (cx, cy, 0.95)
    _add_area("OverheadKey", (cx, cy - 0.5, 4.6), aim, energy=420.0, size=3.2, spread_deg=95.0)
    _add_area("FrontKey", (cx - 2.6, cy - 3.2, 2.8), aim, energy=260.0, size=1.8, spread_deg=75.0)
    _add_area("BackRim", (cx + 2.4, cy + 3.0, 2.8), aim, energy=240.0, size=1.8, spread_deg=75.0)
    _add_area("SideFill", (cx + 3.2, cy - 1.2, 2.0), aim, energy=110.0, size=2.4, spread_deg=105.0)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    data = np.load(SMPL_NPZ, allow_pickle=True)
    verts = data["verts"].astype(np.float32)
    joints = data["joints"].astype(np.float32)
    faces = data["faces"].astype(np.int32)
    T, V, _ = verts.shape
    print(
        f"[OrbitStudio] Loaded {SMPL_NPZ}: T={T} V={V} J={joints.shape[1]} "
        f"{RES_W}x{RES_H}@{FPS}fps cam={CAM_MODE} prop={PROP_MODE} lens={LENS_MM}mm",
        flush=True,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    backend = configure_cuda_gpu(scene)

    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.fps = FPS
    scene.cycles.samples = RENDER_SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 2

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.25

    use_sword = (PROP_MODE == "sword")
    if use_sword:
        sword_mats, sword_grips, sword_tips = compute_sword_transforms(verts, joints, tilt_deg=SWORD_TILT_DEG)
        all_x = np.concatenate([verts[:, :, 0].ravel(), sword_grips[:, 0], sword_tips[:, 0]])
        all_y = np.concatenate([verts[:, :, 1].ravel(), sword_grips[:, 1], sword_tips[:, 1]])
        all_z = np.concatenate([verts[:, :, 2].ravel(), sword_grips[:, 2], sword_tips[:, 2]])
    else:
        sword_mats, sword_tips = None, None
        all_x = verts[:, :, 0].ravel()
        all_y = verts[:, :, 1].ravel()
        all_z = verts[:, :, 2].ravel()

    xmin, xmax = float(all_x.min()), float(all_x.max())
    ymin, ymax = float(all_y.min()), float(all_y.max())
    zmin, zmax = max(0.0, float(all_z.min())), float(all_z.max())
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    print(f"[OrbitStudio] AABB: X=[{xmin:.2f},{xmax:.2f}] Y=[{ymin:.2f},{ymax:.2f}] Z=[{zmin:.2f},{zmax:.2f}] backend={backend}", flush=True)

    build_360_cyclorama(cx=cx, cy=cy, radius=12.0, wall_h=10.0, cove_r=1.5)
    build_lights(cx=cx, cy=cy)

    m = bpy.data.meshes.new("SOMA_Mannequin")
    m.from_pydata(verts[0].tolist(), [], faces.tolist())
    m.update()
    m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    body_obj = bpy.data.objects.new("SOMA_Mannequin", m)
    bpy.context.collection.objects.link(body_obj)
    body_obj.data.materials.append(make_matte_clay_mat("ClayBody043", albedo=0.43, roughness=0.72, specular=0.20, ao_strength=0.45))

    sword_obj = None
    if use_sword:
        mat_blade = make_matte_clay_mat("SwordBlade024", albedo=0.24, roughness=0.45, specular=0.35, ao_strength=0.0)
        mat_guard = make_matte_clay_mat("SwordGuard016", albedo=0.16, roughness=0.55, specular=0.25, ao_strength=0.0)
        mat_grip = make_matte_clay_mat("SwordGrip010", albedo=0.10, roughness=0.75, specular=0.10, ao_strength=0.0)
        sword_obj = create_straight_sword(mat_blade, mat_guard, mat_grip)

    cam_data = bpy.data.cameras.new("OrbitCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = LENS_MM
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("OrbitCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cfill_data = bpy.data.lights.new(name="CamAttachFill", type="AREA")
    cfill_data.energy = 85.0
    cfill_data.size = 1.6
    cfill_data.color = (1.0, 1.0, 1.0)
    cfill_obj = bpy.data.objects.new(name="CamAttachFill", object_data=cfill_data)
    bpy.context.collection.objects.link(cfill_obj)

    aspect = float(RES_W) / float(RES_H)
    tan_h = 18.0 / LENS_MM
    tan_v = (18.0 / aspect) / LENS_MM

    cam_locs, cam_tgts = [], []
    if CAM_MODE in ("static_widescreen", "three_quarter"):
        fixed_deg = 0.0 if CAM_MODE == "static_widescreen" else STATIC_YAW_DEG
        rad = math.radians(fixed_deg)
        tgt = Vector((cx, cy, 0.48 * (zmin + zmax)))
        d_h = (0.5 * (xmax - xmin)) / (0.84 * tan_h)
        d_v = (0.5 * (zmax - zmin)) / (0.84 * tan_v)
        dist = max(d_h, d_v, 3.2) + 0.5 * (ymax - ymin)
        for _ in range(6):
            loc = Vector((tgt.x + dist * math.sin(rad), tgt.y - dist * math.cos(rad), tgt.z + 0.12))
            cam_obj.location = loc
            cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()
            ok = True
            for f in range(0, T, 4):
                pts_chk = [
                    verts[f][verts[f, :, 2].argmax()],
                    verts[f][verts[f, :, 2].argmin()],
                    verts[f][verts[f, :, 0].argmax()],
                    verts[f][verts[f, :, 0].argmin()],
                ]
                if sword_tips is not None:
                    pts_chk.append(sword_tips[f])
                for p in pts_chk:
                    co = world_to_camera_view(scene, cam_obj, Vector(p.tolist()))
                    if co.x < 0.06 or co.x > 0.94 or co.y < 0.06 or co.y > 0.94:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                break
            dist *= 1.06
        final_loc = Vector((tgt.x + dist * math.sin(rad), tgt.y - dist * math.cos(rad), tgt.z + 0.12))
        print(f"[OrbitStudio] {CAM_MODE.upper()} yaw={fixed_deg:+.1f}deg dist={dist:.2f}m", flush=True)
        for _ in range(T):
            cam_locs.append(final_loc)
            cam_tgts.append(tgt)
    else:
        hips_xy = joints[:, IDX_HIPS, :2]
        tgt_xy = _gauss1d(hips_xy, sigma=18.0)
        tgt_z = 0.95
        max_rad_xy = float(np.max(np.linalg.norm(verts[:, :, :2] - tgt_xy[:, None, :], axis=-1)))
        if sword_tips is not None:
            max_rad_xy = max(max_rad_xy, float(np.max(np.linalg.norm(sword_tips[:, :2] - tgt_xy, axis=-1))))
        d_h = max_rad_xy / (0.82 * tan_h)
        d_v = max(zmax - tgt_z, tgt_z) / (0.82 * tan_v)
        orbit_r = max(4.2, d_h + 0.4, d_v + 0.5)
        orbit_z = 1.15
        for f in range(T):
            s = f / max(1, T - 1)
            ease = 0.5 * (1.0 - math.cos(math.pi * s))
            deg = ORBIT_START_DEG + (ORBIT_END_DEG - ORBIT_START_DEG) * ease
            rad = math.radians(deg)
            tx, ty = float(tgt_xy[f, 0]), float(tgt_xy[f, 1])
            lx = tx + orbit_r * math.sin(rad)
            ly = ty - orbit_r * math.cos(rad)
            cam_locs.append(Vector((lx, ly, orbit_z)))
            cam_tgts.append(Vector((tx, ty, tgt_z)))
        print(
            f"[OrbitStudio] ORBIT_3D sweep={ORBIT_START_DEG:+.0f}->{ORBIT_END_DEG:+.0f}deg "
            f"radius={orbit_r:.2f}m z={orbit_z:.2f}m",
            flush=True,
        )

    frame_indices = [int(x.strip()) for x in ONLY_FRAMES.split(",") if x.strip()] if ONLY_FRAMES else list(range(T))
    t_ren = time.time()
    for idx_i, f in enumerate(frame_indices):
        if f < 0 or f >= T:
            continue
        m.vertices.foreach_set("co", verts[f].ravel().tolist())
        m.update()
        if sword_obj is not None:
            sword_obj.matrix_world = sword_mats[f]
        cam_obj.location = cam_locs[f]
        cam_obj.rotation_euler = (cam_tgts[f] - cam_locs[f]).to_track_quat("-Z", "Y").to_euler()
        cam_dir = (cam_tgts[f] - cam_locs[f]).normalized()
        cam_right = cam_dir.cross(Vector((0.0, 0.0, 1.0))).normalized()
        cfill_obj.location = cam_locs[f] + cam_right * 0.8 + Vector((0.0, 0.0, 0.6))
        cfill_obj.rotation_euler = (cam_tgts[f] - cfill_obj.location).to_track_quat("-Z", "Y").to_euler()

        scene.frame_set(f)
        scene.render.filepath = os.path.join(OUT_DIR, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        if (idx_i + 1) % 25 == 0 or (idx_i + 1) == len(frame_indices):
            el = time.time() - t_ren
            fps_eff = (idx_i + 1) / max(1e-3, el)
            eta = (len(frame_indices) - (idx_i + 1)) / max(1e-3, fps_eff)
            print(f"[OrbitStudio] {CAM_MODE}: {idx_i + 1}/{len(frame_indices)} ({fps_eff:.2f} fps, ETA {eta:.1f}s)", flush=True)

    print(f"[OrbitStudio] DONE {CAM_MODE} ({len(frame_indices)}f) in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
