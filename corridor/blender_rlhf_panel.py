"""Blender native 3D interactive RLHF A/B posture review panel.

Usage:
    python scripts/run_blender_v2.py assets/scene/scene_v2.blend --python corridor/blender_rlhf_panel.py

Opens directly in Blender's 3D Viewport N-Panel ("RLHF 姿态评审"):
  - Generates representative wrist combinations & two distinct hard-legal postures (A and B);
  - Lets you freely orbit/zoom 360 deg in real 3D and toggle A / B in-place instantaneously;
  - Records choices ("A 更自然" / "B 更自然" / "两者都很好" / "两者都别扭") to ``cache/rlhf_labels.jsonl``;
  - Includes a 1-click button to retrain ``cache/rlhf_reward.npz`` immediately!
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "upstream" / "pianist", ROOT / "upstream" / "pianist" / "lib"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from corridor.hip_arc import eval_hip_arc, load_hip_arc, solve_leg_fk_frames
from corridor.kinematics_core import elbow_from_swivel, forward_upper_body
from corridor.rlhf_reward import train_rlhf_model
from corridor.schema import load_json
from corridor.tube_solver import AtlasLookup, _IDX_L, _IDX_R
from performer.arm import elbow_circle
from performer.kinematics import Rig
from performer.rig_export import neutral_scene
from performer.staging import LEGS, fit_bench, place_feet

LABELS_PATH = ROOT / "cache" / "rlhf_labels.jsonl"
WEIGHTS_PATH = ROOT / "cache" / "rlhf_reward.npz"

_STATE: dict = {}


def _init_reviewer() -> None:
    if _STATE.get("ready"):
        return
    cal = json.loads((ROOT / "assets" / "calibration" / "hand_calibration.json").read_text(encoding="utf-8"))
    arm, skin, _, _, _ = neutral_scene(cal)
    place_feet(arm, skin)
    fit_bench(skin)

    rig_path = ROOT / "cache" / "rig_v2.json"
    asset = dict(np.load(ROOT / "cache" / "corridor_asset.npz"))
    synergy = load_json(ROOT / "cache" / "rig_synergy.json")
    hip_arc = load_hip_arc(ROOT / "cache" / "hip_arc.npz")
    atlas = AtlasLookup(ROOT / "cache" / "corridor_atlas.npz")
    rig = Rig(rig_path)

    _STATE.update(
        ready=True, arm=arm, skin=skin, rig=rig, asset=asset, synergy=synergy,
        hip_arc=hip_arc, atlas=atlas, rng=random.Random(), count=0, current=None, active="A",
    )
    if LABELS_PATH.is_file():
        _STATE["count"] = sum(1 for l in LABELS_PATH.read_text(encoding="utf-8").splitlines() if l.strip())


def _sample_pair() -> dict:
    """Sample a representative playable (wL, wR) pair and two distinct legal postures (qA, qB)."""
    rng: random.Random = _STATE["rng"]
    asset = _STATE["asset"]
    hip_arc = _STATE["hip_arc"]
    atlas: AtlasLookup = _STATE["atlas"]
    z_top = float(asset["key_top_z"]) + 0.045

    # Mix normal, wide, bass-cluster, and cross-body wrist pairs
    mode = rng.choice(["normal", "bass_both", "treble_both", "wide", "cross_reach"])
    if mode == "normal":
        xL, xR = rng.uniform(-0.35, -0.05), rng.uniform(0.05, 0.35)
    elif mode == "bass_both":
        xL = rng.uniform(-0.52, -0.28)
        xR = xL + rng.uniform(0.14, 0.28)
    elif mode == "treble_both":
        xR = rng.uniform(0.28, 0.52)
        xL = xR - rng.uniform(0.14, 0.28)
    elif mode == "wide":
        xL, xR = rng.uniform(-0.52, -0.30), rng.uniform(0.30, 0.52)
    else:
        xL, xR = rng.uniform(-0.20, 0.05), rng.uniform(-0.12, 0.15)
        if xR - xL < 0.12:
            xR = xL + 0.12

    wL = np.array([xL, rng.uniform(-0.19, -0.13), z_top + rng.uniform(-0.01, 0.03)], dtype=np.float64)
    wR = np.array([xR, rng.uniform(-0.19, -0.13), z_top + rng.uniform(-0.01, 0.03)], dtype=np.float64)

    def _draw_pose(s_val: float, spread: float) -> np.ndarray:
        hip = eval_hip_arc(hip_arc, s_val)
        cL, QL, loL, hiL, _ = atlas.query("L", wL - hip)
        cR, QR, loR, hiR, _ = atlas.query("R", wR - hip)
        H = np.zeros((7, 7), dtype=np.float64)
        rhs = np.zeros(7, dtype=np.float64)
        H[np.ix_(_IDX_L, _IDX_L)] += QL
        rhs[_IDX_L] += QL @ cL
        H[np.ix_(_IDX_R, _IDX_R)] += QR
        rhs[_IDX_R] += QR @ cR
        H += 1e-4 * np.eye(7)
        mean_u = np.linalg.solve(H, rhs)
        cov_u = np.linalg.inv(H)
        L_cov = np.linalg.cholesky(0.5 * (cov_u + cov_u.T) + 1e-6 * np.eye(7))
        z = np.array([rng.gauss(0.0, 1.0) for _ in range(7)])
        z /= max(float(np.linalg.norm(z)), 1e-6)
        u = mean_u + spread * (L_cov @ z)
        return np.r_[s_val, u]

    s_mid = float(np.clip(0.5 * (xL + xR) * 0.45, hip_arc.s_min, hip_arc.s_max))
    sA = float(np.clip(s_mid + rng.uniform(-0.04, 0.04), hip_arc.s_min, hip_arc.s_max))
    sB = float(np.clip(s_mid + rng.uniform(-0.07, 0.07), hip_arc.s_min, hip_arc.s_max))
    qA = _draw_pose(sA, spread=0.55)
    qB = _draw_pose(sB, spread=0.85)
    return {"mode": mode, "wL": wL, "wR": wR, "qA": qA, "qB": qB}


def _apply_pose_to_viewport(wL: np.ndarray, wR: np.ndarray, q8: np.ndarray) -> None:
    arm = _STATE["arm"]
    rig: Rig = _STATE["rig"]
    asset = _STATE["asset"]
    synergy = _STATE["synergy"]
    hip_arc = _STATE["hip_arc"]
    bones_cfg = synergy["bones"]

    hip = eval_hip_arc(hip_arc, float(q8[0]))
    fk = forward_upper_body(asset, synergy, hip, q8[1], q8[2], q8[3], q8[4], q8[5])

    # Apply hip slide to slide bone
    sb = arm.pose.bones[bones_cfg["slide"]]
    to_local = np.linalg.inv(asset["slide_pre"][:3, :3])
    sb.location = tuple(to_local @ hip)

    # Apply spine + neck
    for i, bn in enumerate(bones_cfg["spine"] + [bones_cfg["neck"]]):
        pb = arm.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = tuple(fk["spine_quats"][i])

    # Apply collarbones + arms
    for h, w_pos, phi_idx, side in (("L", wL, 6, -1.0), ("R", wR, 7, +1.0)):
        cpb = arm.pose.bones[bones_cfg["collar"][h]]
        cpb.rotation_mode = "QUATERNION"
        cpb.rotation_quaternion = tuple(fk["collar_quats"][h])

        arm_obj = rig.arms[h]
        pre_u = fk["shoulder_pre"][h].copy()
        s_pos = pre_u[:3, 3]
        l1, l2 = float(arm_obj.l1), float(arm_obj.l2)
        d = float(np.linalg.norm(w_pos - s_pos))
        if d >= 0.995 * (l1 + l2):
            pre_u[:3, 3] = w_pos - (w_pos - s_pos) / max(d, 1e-9) * (0.995 * (l1 + l2))
            s_pos = pre_u[:3, 3]
        e_pt, _, _ = elbow_from_swivel(s_pos, w_pos, l1, l2, side, float(q8[phi_idx]))
        center, _, t_ax, q_ax = elbow_circle(s_pos, w_pos, l1, l2, side)
        ang = math.atan2(float((e_pt - center) @ q_ax), float((e_pt - center) @ t_ax))
        pose = arm_obj.pose(w_pos, 0.0, 0.0, pre_upper_world=pre_u, elbow_angle=ang)
        for bn, qv in pose["local"].items():
            pb = arm.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = tuple(qv)

    # Apply 2-bone leg FK
    leg_q = solve_leg_fk_frames(asset, hip[None, :])
    for h in ("L", "R"):
        for j, bn in enumerate(LEGS[h]):
            pb = arm.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = tuple(leg_q[h][0, j])

    bpy.context.view_layer.update()


class RLHF_OT_NextPair(bpy.types.Operator):
    bl_idname = "corridor.rlhf_next"
    bl_label = "生成下一组 A/B 对比姿态"

    def execute(self, context):
        _init_reviewer()
        _STATE["current"] = _sample_pair()
        _STATE["active"] = "A"
        cur = _STATE["current"]
        _apply_pose_to_viewport(cur["wL"], cur["wR"], cur["qA"])
        return {"FINISHED"}


class RLHF_OT_Show(bpy.types.Operator):
    bl_idname = "corridor.rlhf_show"
    bl_label = "切换查看姿态"
    which: bpy.props.StringProperty(default="A")

    def execute(self, context):
        cur = _STATE.get("current")
        if cur is None:
            return {"CANCELLED"}
        _STATE["active"] = self.which
        _apply_pose_to_viewport(cur["wL"], cur["wR"], cur["qA"] if self.which == "A" else cur["qB"])
        return {"FINISHED"}


class RLHF_OT_Vote(bpy.types.Operator):
    bl_idname = "corridor.rlhf_vote"
    bl_label = "记录标注并切下一组"
    choice: bpy.props.StringProperty(default="A")

    def execute(self, context):
        cur = _STATE.get("current")
        if cur is None:
            return {"CANCELLED"}
        hipA = eval_hip_arc(_STATE["hip_arc"], float(cur["qA"][0]))
        row = {
            "mode": cur["mode"],
            "choice": self.choice,
            "wL_rel": (cur["wL"] - hipA).tolist(),
            "wR_rel": (cur["wR"] - hipA).tolist(),
            "qA": cur["qA"].tolist(),
            "qB": cur["qB"].tolist(),
        }
        LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LABELS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        _STATE["count"] += 1
        _STATE["current"] = _sample_pair()
        _STATE["active"] = "A"
        nxt = _STATE["current"]
        _apply_pose_to_viewport(nxt["wL"], nxt["wR"], nxt["qA"])
        return {"FINISHED"}


class RLHF_OT_Train(bpy.types.Operator):
    bl_idname = "corridor.rlhf_train"
    bl_label = "用已标注数据训练自然度模型"

    def execute(self, context):
        if not LABELS_PATH.is_file():
            self.report({"WARNING"}, "还没有标注数据，请先标注至少 20 组。")
            return {"CANCELLED"}
        stats = train_rlhf_model(LABELS_PATH, _STATE["synergy"], WEIGHTS_PATH)
        self.report({"INFO"}, f"自然度模型训练完成：{stats}")
        return {"FINISHED"}


class RLHF_PT_Panel(bpy.types.Panel):
    bl_label = "RLHF 3D 姿态评审"
    bl_idname = "VIEW3D_PT_corridor_rlhf"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RLHF评审"

    def draw(self, context):
        lay = self.layout
        lay.label(text=f"已标注组数：{_STATE.get('count', 0)}")
        cur = _STATE.get("current")
        if cur is None:
            lay.operator("corridor.rlhf_next", text="开始 3D A/B 评审")
            return
        lay.label(text=f"当前场景：{cur['mode']}  |  正在看：姿态 {_STATE.get('active')}")
        row = lay.row(align=True)
        opA = row.operator("corridor.rlhf_show", text="看姿态 A", depress=(_STATE.get("active") == "A"))
        opA.which = "A"
        opB = row.operator("corridor.rlhf_show", text="看姿态 B", depress=(_STATE.get("active") == "B"))
        opB.which = "B"
        lay.separator()
        for label_txt, key in (
            ("姿态 A 更自然", "A"),
            ("姿态 B 更自然", "B"),
            ("两者都很好", "both_good"),
            ("两者都别扭（负样本）", "both_bad"),
        ):
            op = lay.operator("corridor.rlhf_vote", text=label_txt)
            op.choice = key
        lay.separator()
        lay.operator("corridor.rlhf_next", text="跳过此组")
        lay.operator("corridor.rlhf_train", text="训练自然度模型 R_θ")


for _cls in (RLHF_OT_NextPair, RLHF_OT_Show, RLHF_OT_Vote, RLHF_OT_Train, RLHF_PT_Panel):
    bpy.utils.register_class(_cls)
print("RLHF_PANEL_REGISTERED — 在 Blender 3D 视口按 N 键打开 'RLHF评审' 标签页即可开始 360° 标注！", flush=True)
