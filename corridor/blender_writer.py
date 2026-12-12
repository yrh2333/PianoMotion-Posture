"""Convert corridor 8D trajectory into exact Blender-ready motion.npz curves and bake performer.blend.

Can be used both as a Python library (``bake_motion_arrays``) and as a Blender CLI writer:
    python scripts/run_blender_v2.py -b assets/scene/scene_v2.blend --python-exit-code 1 \
        --python corridor/blender_writer.py -- --run-dir output/test/my_corridor_run
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "upstream" / "pianist") not in sys.path:
    sys.path.insert(0, str(ROOT / "upstream" / "pianist"))

from corridor.hip_arc import solve_leg_fk_frames
from corridor.kinematics_core import elbow_from_swivel, forward_upper_body
from corridor.schema import CorridorResult


def bake_motion_arrays(
    base_motion: dict[str, np.ndarray],
    corridor_res: CorridorResult,
    rig_path: Path,
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Replace upper-body, hip-slide, collar, arm, and leg arrays in base_motion using corridor_res.

    Finger curves (L/R_root_q, L/R_child_euler), key_depth, damper, and audio stay untouched.
    """
    from performer.arm import elbow_circle
    from performer.kinematics import Rig

    rig = Rig(rig_path)
    out = {k: np.array(v, copy=True) for k, v in base_motion.items()}
    T = len(corridor_res.times)

    spine_q = np.zeros((T, 4, 4), dtype=np.float64)
    torso_q = np.zeros((T, 4), dtype=np.float64)
    collar_q = {h: np.zeros((T, 4), dtype=np.float64) for h in ("L", "R")}
    arm_q = {h: np.zeros((T, 4, 4), dtype=np.float64) for h in ("L", "R")}
    arm_ok = {h: np.ones(T, dtype=bool) for h in ("L", "R")}
    palm_deg = {h: np.zeros(T, dtype=np.float64) for h in ("L", "R")}
    stretch_frames = {"L": 0, "R": 0}

    q = corridor_res.q
    hips = corridor_res.hip_offset
    w_arr = {h: out[f"{h}_wrist"] for h in ("L", "R")}
    p_arr = {h: out[f"{h}_pitch"] if f"{h}_pitch" in out else None for h in ("L", "R")}

    for i in range(T):
        fk = forward_upper_body(asset, synergy, hips[i], q[i, 1], q[i, 2], q[i, 3], q[i, 4], q[i, 5])
        spine_q[i] = fk["spine_quats"]
        torso_q[i] = fk["spine_quats"][0]
        for h, phi_idx, side in (("L", 6, -1.0), ("R", 7, +1.0)):
            collar_q[h][i] = fk["collar_quats"][h]
            pre_u = fk["shoulder_pre"][h].copy()
            s_pos = pre_u[:3, 3]
            wv = w_arr[h][i]
            w_pos = wv[:3].astype(np.float64)
            arm = rig.arms[h]
            l1, l2 = float(arm.l1), float(arm.l2)
            d_vec = w_pos - s_pos
            dist = float(np.linalg.norm(d_vec))
            max_reach = 0.996 * (l1 + l2)
            min_reach = abs(l1 - l2) + 0.002
            if dist >= max_reach or dist <= min_reach:
                # Track honestly; gently clamp wrist-reach target along line so arm solver stays finite
                stretch_frames[h] += 1
                arm_ok[h][i] = False
                target_d = max_reach if dist >= max_reach else min_reach
                pre_u[:3, 3] = w_pos - (d_vec / max(dist, 1e-9)) * target_d
                s_pos = pre_u[:3, 3]

            # Convert our corridor swivel angle phi_deg into exact angle on upstream's elbow_circle
            elbow_pt, _, _ = elbow_from_swivel(s_pos, w_pos, l1, l2, side, float(q[i, phi_idx]))
            center, radius, t_ax, q_ax = elbow_circle(s_pos, w_pos, l1, l2, side)
            e_rel = elbow_pt - center
            ang = math.atan2(float(e_rel @ q_ax), float(e_rel @ t_ax))

            pitch_i = float(p_arr[h][i]) if p_arr[h] is not None else None
            pose = arm.pose(w_pos, float(wv[3]), float(wv[4]), pre_upper_world=pre_u, elbow_angle=ang, pitch=pitch_i)
            names = arm.names
            arm_q[h][i, 0] = pose["local"][names["upper"]]
            arm_q[h][i, 1] = pose["local"][names["elbow"]]
            arm_q[h][i, 2] = pose["local"][names["wrist"]]
            arm_q[h][i, 3] = pose["local"][names["twist"]]
            palm_deg[h][i] = float(pose["palm_forearm_deg"])

    # Per-frame 2-bone leg FK keeping both feet locked to floor & damper pedal during hip arc slide!
    damper = out.get("damper")
    if damper is not None:
        # Subtle right-ankle depression (~6 mm vertical drop during full pedal press) while heel stays anchored
        ankle_r_targets = asset["leg_ankle_R"][None, :] + np.column_stack([
            np.zeros(T), np.zeros(T), -0.006 * np.clip(damper, 0.0, 1.0)
        ])
    else:
        ankle_r_targets = None
    leg_q = solve_leg_fk_frames(asset, hips, ankle_r_targets=ankle_r_targets)

    out["slide"] = hips
    out["spine"] = spine_q
    out["torso"] = torso_q
    for h in ("L", "R"):
        out[f"{h}_collar_q"] = collar_q[h]
        out[f"{h}_arm_q"] = arm_q[h]
        out[f"{h}_arm_ok"] = arm_ok[h]
        out[f"{h}_palm_deg"] = palm_deg[h]
        out[f"{h}_leg_q"] = leg_q[h]
    out["corridor_q"] = q
    out["corridor_det"] = corridor_res.ellipsoid_det
    out["corridor_margin_mm"] = corridor_res.margin_mm

    stats = {
        "stretch_frames": stretch_frames,
        "palm_vs_forearm_deg": {
            h: {
                "p50": round(float(np.median(palm_deg[h])), 1),
                "p5": round(float(np.percentile(palm_deg[h], 5)), 1),
                "min": round(float(palm_deg[h].min()), 1),
            }
            for h in ("L", "R")
        },
    }
    return out, stats


def _blender_write_main() -> None:
    import bpy

    sys.path.insert(0, str(ROOT / "upstream" / "pianist" / "lib"))
    from performer.blender_main import (
        add_audio,
        continuous_quaternions,
        native_check,
        strip_mmd_helpers,
        write_animation,
        write_curve,
    )
    from performer.rig_export import neutral_scene
    from performer.staging import LEGS, PIANO_DAMPER, fit_bench, place_feet

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out_dir = Path(args.run_dir).resolve()
    t0 = time.perf_counter()

    strip_mmd_helpers()
    cal_path = Path(os.environ.get("PIANOMOTION_HAND_CALIBRATION") or ROOT / "assets" / "calibration" / "hand_calibration.json")
    rig_path = Path(os.environ.get("PIANOMOTION_RIG") or ROOT / "cache" / "rig_v2.json")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    rig = json.loads(rig_path.read_text(encoding="utf-8"))

    arm, skin, _, _, _ = neutral_scene(cal)
    contacts = place_feet(arm, skin)
    bench_drop = fit_bench(skin)

    motion = dict(np.load(out_dir / "motion.npz"))
    frames = write_animation(arm, skin, rig, motion)

    # Write per-frame hip-slide-coupled 2-bone leg FK curves so feet stay planted while hips glide!
    for h in ("L", "R"):
        key = f"{h}_leg_q"
        if key in motion:
            for j, bone_name in enumerate(LEGS[h]):
                pb = arm.pose.bones[bone_name]
                pb.rotation_mode = "QUATERNION"
                write_curve(pb, "rotation_quaternion", frames, continuous_quaternions(motion[key][:, j]))

    # Animate piano sustain pedal mesh cleanly from motion['damper']
    if "damper" in motion and PIANO_DAMPER in bpy.data.objects:
        pedal = bpy.data.objects[PIANO_DAMPER]
        pedal.animation_data_clear()
        pedal.rotation_mode = "XYZ"
        # Same natural ~4 deg downward rotation around X as staging.animate_damper
        pedal_rad = np.radians(4.013) * np.clip(motion["damper"], 0.0, 1.0)
        write_curve(pedal, "rotation_euler", frames, pedal_rad, index=0)

    audio_frames = add_audio(out_dir / "preview.wav") if (out_dir / "preview.wav").exists() else 0
    if audio_frames:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, math.ceil(audio_frames))

    # Run native checks BEFORE save_as_mainfile to avoid Blender 5.2 / Python 3.13 post-save NumPy heap bug
    check = native_check(skin, rig_path, motion, frames)

    # Independent native foot-plant check under hip slide (measures max ankle drift in mm across sampled frames)
    scene = bpy.context.scene
    step = max(1, int(round(2.0 * float(motion["rate"]))))
    scene.frame_set(1)
    ankle_ref = {h: np.array(arm.matrix_world @ arm.pose.bones[LEGS[h][2]].head, dtype=np.float64) for h in ("L", "R")}
    max_ankle_drift = {"L": 0.0, "R": 0.0}
    for i in range(0, len(frames), step):
        fr = frames[i]
        scene.frame_set(int(math.floor(fr)), subframe=float(fr - math.floor(fr)))
        for h in ("L", "R"):
            pos = np.array(arm.matrix_world @ arm.pose.bones[LEGS[h][2]].head, dtype=np.float64)
            # For R, exclude intentional vertical pedal press Z when measuring horizontal slip
            diff = pos - ankle_ref[h]
            slip = float(np.linalg.norm(diff[:2])) if h == "R" else float(np.linalg.norm(diff))
            max_ankle_drift[h] = max(max_ankle_drift[h], slip * 1000.0)

    # Return cleanly to frame 1 and save as the final Blender operation
    scene.frame_set(1)
    blend_path = out_dir / "performer.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), relative_remap=True)

    report_path = out_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    report["blender"] = {
        "blend": str(blend_path),
        "frames": int(len(frames)),
        "frame_end": int(bpy.context.scene.frame_end),
        "audio_frames": int(audio_frames),
        "native_check": check,
        "staging": {
            "bench_drop_mm": round(bench_drop * 1000.0, 3),
            "feet_miss_mm": contacts["miss_mm"],
            "hip_slide_ankle_drift_mm": {h: round(v, 3) for h, v in max_ankle_drift.items()},
        },
        "write_seconds": round(time.perf_counter() - t0, 2),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "CORRIDOR_PERFORMER_SAVED",
        blend_path,
        json.dumps({"native_check": check, "ankle_drift_mm": report["blender"]["staging"]["hip_slide_ankle_drift_mm"]}),
        flush=True,
    )


if __name__ == "__main__":
    _blender_write_main()
