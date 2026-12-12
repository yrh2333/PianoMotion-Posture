"""Blender one-time asset extractor for the high-dimensional corridor solver.

Usage (via portable Blender launcher):
    python scripts/run_blender_v2.py -b assets/scene/scene_v2.blend --python-exit-code 1 \
        --python corridor/asset_export.py -- --out-dir cache

Produces:
  - ``cache/rig_synergy.json``    : human-readable core joint annotations & synergy matrix B
  - ``cache/corridor_asset.npz``  : exact 3-spine deformable trunk clouds, arm radii, leg/pedal/bench geometry
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream" / "pianist"))
sys.path.insert(0, str(ROOT / "upstream" / "pianist" / "lib"))

from corridor.schema import default_synergy_config, save_json
from performer.rig_export import ARM_BONES, neutral_scene
from performer.staging import fit_bench, place_feet
from thumb_driver import mesh_world


def _mat4(m) -> np.ndarray:
    return np.asarray([list(row) for row in m], dtype=np.float64)


def _bone_pre(arm, pb) -> np.ndarray:
    if pb.parent is None:
        m = arm.matrix_world @ pb.bone.matrix_local
    else:
        m = arm.matrix_world @ pb.parent.matrix @ pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local
    return _mat4(m)


def _bone_world(arm, pb) -> np.ndarray:
    return _mat4(arm.matrix_world @ pb.matrix)


def _downsample_grid(pts: np.ndarray, voxel_m: float = 0.012) -> np.ndarray:
    """Deterministic spatial voxel downsampling so collision point clouds stay dense yet compact."""
    if len(pts) == 0:
        return pts.reshape(0, 3)
    keys = np.floor(pts / voxel_m).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)].astype(np.float32)


def _segment_radii(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (core_radius_p55, sleeve_radius_p88) around segment a->b."""
    if len(pts) == 0:
        return 0.036, 0.048
    d = b - a
    denom = max(float(d @ d), 1e-12)
    t = np.clip((pts - a) @ d / denom, 0.0, 1.0)
    dist = np.linalg.norm(pts - (a + t[:, None] * d), axis=1)
    # Exclude extreme shoulder/wrist flare vertices near endpoints
    mid = (t >= 0.15) & (t <= 0.90)
    use = dist[mid] if mid.sum() >= 12 else dist
    return float(np.percentile(use, 55)), float(np.percentile(use, 88))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "cache"))
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_path = Path(os.environ.get("PIANOMOTION_HAND_CALIBRATION") or ROOT / "assets" / "calibration" / "hand_calibration.json")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    # Put scene in exact same neutral + staged state as blender_main.py
    arm, skin, drivers, body, keyboard = neutral_scene(cal)
    foot_contacts = place_feet(arm, skin)
    bench_drop = fit_bench(skin)
    bpy.context.view_layer.update()

    synergy = default_synergy_config()
    bones_cfg = synergy["bones"]

    # Evaluate deformed mesh in world space
    coords, _ = mesh_world(skin)
    coords = np.asarray(coords, dtype=np.float64)
    vg_names = [g.name for g in skin.vertex_groups]
    valid_bones = set(arm.data.bones.keys())
    dominant = np.full(len(skin.data.vertices), "", dtype=object)
    for v in skin.data.vertices:
        groups = [g for g in v.groups if vg_names[g.group] in valid_bones and g.weight > 0]
        if groups:
            dominant[v.index] = vg_names[max(groups, key=lambda g: g.weight).group]

    # 1. Spine chain (3 segments + neck)
    spine_names = bones_cfg["spine"]
    spine_world = np.stack([_bone_world(arm, arm.pose.bones[n]) for n in spine_names], axis=0)
    spine_pre = np.stack([_bone_pre(arm, arm.pose.bones[n]) for n in spine_names], axis=0)
    spine_heads = np.stack([np.array(arm.matrix_world @ arm.pose.bones[n].head, dtype=np.float64) for n in spine_names], axis=0)

    neck_pb = arm.pose.bones[bones_cfg["neck"]]
    neck_world = _bone_world(arm, neck_pb)
    neck_pre = _bone_pre(arm, neck_pb)
    neck_head = np.array(arm.matrix_world @ neck_pb.head, dtype=np.float64)

    # 2. Deformable trunk collision points grouped by spine segment (0, 1, 2)
    # Assign vertices weighted to spine bones (plus 上半身1 if present) to their respective segment's local frame
    seg_map = {spine_names[0]: 0, "上半身1": 0, spine_names[1]: 1, spine_names[2]: 2}
    trunk_pts_local = []
    trunk_seg_ids = []
    for bone_name, seg_id in seg_map.items():
        mask = dominant == bone_name
        if not np.any(mask):
            continue
        pts_w = coords[mask]
        # Keep torso height band (above seat, below chin) so skirt/collar ribbons don't pollute torso core
        z_lo = float(spine_heads[0, 2]) - 0.04
        z_hi = float(neck_head[2]) + 0.02
        pts_w = pts_w[(pts_w[:, 2] >= z_lo) & (pts_w[:, 2] <= z_hi)]
        pts_w = _downsample_grid(pts_w, voxel_m=0.014)
        # Store in segment's orthonormal world-scale frame anchored at spine_heads[seg_id]
        M = spine_world[seg_id]
        R = M[:3, :3] / np.maximum(np.linalg.norm(M[:3, :3], axis=0, keepdims=True), 1e-12)
        local = (pts_w - spine_heads[seg_id]) @ R
        trunk_pts_local.append(local.astype(np.float32))
        trunk_seg_ids.append(np.full(len(local), seg_id, dtype=np.int32))
    trunk_pts_local = np.concatenate(trunk_pts_local, axis=0) if trunk_pts_local else np.zeros((0, 3), dtype=np.float32)
    trunk_seg_ids = np.concatenate(trunk_seg_ids, axis=0) if trunk_seg_ids else np.zeros((0,), dtype=np.int32)

    # 3. Collarbones & Arms
    collar_world, collar_pre, collar_head, collar_ahead = {}, {}, {}, {}
    shoulder_ref, arm_l1, arm_l2 = {}, {}, {}
    arm_core_radii, arm_sleeve_radii = {}, {}
    neutral_wrist = {}
    for h, side_ch in (("L", "左"), ("R", "右")):
        c_pb = arm.pose.bones[bones_cfg["collar"][h]]
        collar_world[h] = _bone_world(arm, c_pb)
        collar_pre[h] = _bone_pre(arm, c_pb)
        collar_head[h] = np.array(arm.matrix_world @ c_pb.head, dtype=np.float64)

        drv = drivers[h]
        shoulder_ref[h] = _mat4(drv.pre_upper_world)
        nw = np.array(cal["hands"][h]["neutral_wrist"], dtype=np.float64)
        neutral_wrist[h] = nw
        ahead = nw - shoulder_ref[h][:3, 3]
        ahead[2] = 0.0
        ahead /= max(float(np.linalg.norm(ahead)), 1e-9)
        collar_ahead[h] = ahead
        arm_l1[h] = float(drv.l1)
        arm_l2[h] = float(drv.l2)

        s_pos = np.array(arm.matrix_world @ arm.pose.bones[side_ch + "腕"].head, dtype=np.float64)
        e_pos = np.array(arm.matrix_world @ arm.pose.bones[side_ch + "ひじ"].head, dtype=np.float64)
        w_pos = np.array(arm.matrix_world @ arm.pose.bones[side_ch + "手首"].head, dtype=np.float64)
        u_mask = np.isin(dominant, ARM_BONES[side_ch]["upper"])
        f_mask = np.isin(dominant, ARM_BONES[side_ch]["fore"])
        uc, us = _segment_radii(coords[u_mask], s_pos, e_pos)
        fc, fs = _segment_radii(coords[f_mask], e_pos, w_pos)
        arm_core_radii[h] = np.array([uc, fc], dtype=np.float64)
        arm_sleeve_radii[h] = np.array([us, fs], dtype=np.float64)

    # 4. Legs, Feet, Pedal, Bench, and Keyboard geometry (for Hip Posture Arc & per-frame Leg IK)
    leg_hip, leg_knee, leg_ankle = {}, {}, {}
    leg_pre, leg_world = {}, {}
    for h in ("L", "R"):
        thigh_n, shin_n, ankle_n = bones_cfg["leg"][h]
        p_t, p_s, p_a = arm.pose.bones[thigh_n], arm.pose.bones[shin_n], arm.pose.bones[ankle_n]
        leg_hip[h] = np.array(arm.matrix_world @ p_t.head, dtype=np.float64)
        leg_knee[h] = np.array(arm.matrix_world @ p_s.head, dtype=np.float64)
        leg_ankle[h] = np.array(arm.matrix_world @ p_a.head, dtype=np.float64)
        leg_pre[h] = np.stack([_bone_pre(arm, p_t), _bone_pre(arm, p_s), _bone_pre(arm, p_a)], axis=0)
        leg_world[h] = np.stack([_bone_world(arm, p_t), _bone_world(arm, p_s), _bone_world(arm, p_a)], axis=0)

    seat_obj = bpy.data.objects.get("bench_seat")
    seat_pts = np.array([list(seat_obj.matrix_world @ Vector(c)) for c in seat_obj.bound_box], dtype=np.float64)
    bench_min, bench_max = seat_pts.min(axis=0), seat_pts.max(axis=0)

    pedal_obj = bpy.data.objects.get("piano_part_034")
    pedal_pts = np.array([list(pedal_obj.matrix_world @ Vector(c)) for c in pedal_obj.bound_box], dtype=np.float64)
    pedal_min, pedal_max = pedal_pts.min(axis=0), pedal_pts.max(axis=0)

    kb_vals = list(keyboard.values())
    key_bmin = np.min([k["bounds_min"] for k in kb_vals], axis=0)
    key_bmax = np.max([k["bounds_max"] for k in kb_vals], axis=0)
    keybed_bottom_z = float(key_bmin[2]) - 0.050
    key_top_z = float(np.median([k["top_z"] for k in kb_vals]))
    white_front_y = float(min(k["bounds_min"][1] for p, k in keyboard.items() if int(p) % 12 not in (1, 3, 6, 8, 10)))
    black_front_y = float(min(k["bounds_min"][1] for p, k in keyboard.items() if int(p) % 12 in (1, 3, 6, 8, 10)))

    # Slide bone basis
    slide_pb = arm.pose.bones[bones_cfg["slide"]]
    slide_pre = _bone_pre(arm, slide_pb)

    synergy["measured_summary"] = {
        "scene": bpy.data.filepath,
        "bench_drop_mm": round(bench_drop * 1000.0, 3),
        "feet_miss_mm": foot_contacts["miss_mm"],
        "arm_lengths_mm": {h: [round(arm_l1[h] * 1000.0, 2), round(arm_l2[h] * 1000.0, 2)] for h in "LR"},
        "arm_core_radii_mm": {h: [round(v * 1000.0, 2) for v in arm_core_radii[h]] for h in "LR"},
        "arm_sleeve_radii_mm": {h: [round(v * 1000.0, 2) for v in arm_sleeve_radii[h]] for h in "LR"},
        "trunk_points": int(len(trunk_pts_local)),
        "key_x_span_mm": [round(float(key_bmin[0]) * 1000.0, 2), round(float(key_bmax[0]) * 1000.0, 2)],
        "d4_center_x_mm": round(float(keyboard["62"]["center_x"]) * 1000.0, 3),
        "key_top_z_mm": round(key_top_z * 1000.0, 2),
        "keybed_bottom_z_mm": round(keybed_bottom_z * 1000.0, 2),
        "pedal_center_mm": [round(float(v) * 1000.0, 2) for v in 0.5 * (pedal_min + pedal_max)],
        "bench_x_mm": [round(float(bench_min[0]) * 1000.0, 2), round(float(bench_max[0]) * 1000.0, 2)],
    }
    save_json(out_dir / "rig_synergy.json", synergy)

    np.savez_compressed(
        out_dir / "corridor_asset.npz",
        arm_world=_mat4(arm.matrix_world),
        slide_pre=slide_pre,
        spine_world=spine_world,
        spine_pre=spine_pre,
        spine_heads=spine_heads,
        neck_world=neck_world,
        neck_pre=neck_pre,
        neck_head=neck_head,
        trunk_pts_local=trunk_pts_local,
        trunk_seg_ids=trunk_seg_ids,
        collar_world_L=collar_world["L"],
        collar_world_R=collar_world["R"],
        collar_pre_L=collar_pre["L"],
        collar_pre_R=collar_pre["R"],
        collar_head_L=collar_head["L"],
        collar_head_R=collar_head["R"],
        collar_ahead_L=collar_ahead["L"],
        collar_ahead_R=collar_ahead["R"],
        shoulder_ref_L=shoulder_ref["L"],
        shoulder_ref_R=shoulder_ref["R"],
        neutral_wrist_L=neutral_wrist["L"],
        neutral_wrist_R=neutral_wrist["R"],
        arm_lengths_L=np.array([arm_l1["L"], arm_l2["L"]], dtype=np.float64),
        arm_lengths_R=np.array([arm_l1["R"], arm_l2["R"]], dtype=np.float64),
        arm_core_radii_L=arm_core_radii["L"],
        arm_core_radii_R=arm_core_radii["R"],
        arm_sleeve_radii_L=arm_sleeve_radii["L"],
        arm_sleeve_radii_R=arm_sleeve_radii["R"],
        leg_hip_L=leg_hip["L"],
        leg_hip_R=leg_hip["R"],
        leg_knee_L=leg_knee["L"],
        leg_knee_R=leg_knee["R"],
        leg_ankle_L=leg_ankle["L"],
        leg_ankle_R=leg_ankle["R"],
        leg_pre_L=leg_pre["L"],
        leg_pre_R=leg_pre["R"],
        leg_world_L=leg_world["L"],
        leg_world_R=leg_world["R"],
        bench_min=bench_min,
        bench_max=bench_max,
        pedal_min=pedal_min,
        pedal_max=pedal_max,
        key_bmin=key_bmin,
        key_bmax=key_bmax,
        keybed_bottom_z=np.array(keybed_bottom_z, dtype=np.float64),
        key_top_z=np.array(key_top_z, dtype=np.float64),
        white_front_y=np.array(white_front_y, dtype=np.float64),
        black_front_y=np.array(black_front_y, dtype=np.float64),
    )
    print("CORRIDOR_ASSET_EXPORTED", out_dir / "corridor_asset.npz", json.dumps(synergy["measured_summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
