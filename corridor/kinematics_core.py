"""Shared analytic kinematics for the synergy spine (matrix B), collarbones, and arms.

Pure NumPy — used by the online tube solver, RLHF reviewer, and Blender writer.
Coordinate convention (D4-aligned):
  +X = treble (right), +Y = toward piano keys (forward), +Z = up.
Rotation conventions:
  - torso_yaw (deg): around +Z (+ turns chest toward left/bass; - turns toward right/treble).
  - side_lean (deg): around rotated local +Y (+ leans right/treble; - leans left/bass).
  - forward_pitch (deg): around rotated local -X (+ leans chest forward toward +Y keys).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from corridor.hip_arc import _mat3_to_quat


def rot_axis(axis: tuple[float, float, float], deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    x, y, z = axis
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ], dtype=np.float64)


def about(R: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pivot - R @ pivot
    return T


def forward_upper_body(
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
    hip_offset: np.ndarray,
    torso_yaw: float,
    forward_pitch: float,
    side_lean: float,
    collar_L: float,
    collar_R: float,
) -> dict[str, Any]:
    """Evaluate exact 3-segment synergy spine, neck counter-stabilization, and L/R collarbones.

    Returns world transforms for each spine segment, local Blender quaternions for spine+neck+collars,
    and updated shoulder world pre-matrices (for analytic arm IK).
    """
    syn = synergy["synergy_matrix"]
    w_yaw = syn["torso_yaw_spine"]
    w_pitch = syn["forward_pitch_spine"]
    w_side = syn["side_lean_spine"]
    shrug = float(syn["forward_pitch_shrug_deg_per_deg"]) * max(0.0, float(forward_pitch))
    lift_ratio = float(syn["collar_lift_ratio"])

    heads = asset["spine_heads"]    # (3, 3)
    s_pre = asset["spine_pre"]      # (3, 4, 4)
    s_w0 = asset["spine_world"]     # (3, 4, 4)

    # Root translation from hip arc
    T_root = np.eye(4, dtype=np.float64)
    T_root[:3, 3] = hip_offset

    T = T_root.copy()
    seg_transforms = []   # cumulative delta transform for each segment (0, 1, 2)
    spine_quats = np.zeros((4, 4), dtype=np.float64)  # 3 spine + 1 neck

    for i in range(3):
        # Local rotation order: yaw around +Z first so side_lean & forward_pitch follow the turned torso!
        R_i = (
            rot_axis((0.0, 0.0, 1.0), float(torso_yaw) * float(w_yaw[i]))
            @ rot_axis((0.0, 1.0, 0.0), float(side_lean) * float(w_side[i]))
            @ rot_axis((1.0, 0.0, 0.0), -float(forward_pitch) * float(w_pitch[i]))
        )
        # Pivot in current world frame
        p_i = (T @ np.r_[heads[i], 1.0])[:3]
        D_i = about(T[:3, :3] @ R_i @ T[:3, :3].T, p_i)
        T_next = D_i @ T
        # Blender local quaternion relative to parent bone's moving frame:
        # Bone world matrix = T_next @ s_w0[i]; parent moved by T, so local = inv(T @ s_pre[i]) @ (T_next @ s_w0[i])
        M_local = np.linalg.inv(T @ s_pre[i]) @ (T_next @ s_w0[i])
        spine_quats[i] = _mat3_to_quat(M_local[:3, :3])
        T = T_next
        seg_transforms.append(T.copy())

    # Neck counter-stabilization (keeps head steady & facing keyboard)
    neck_head = (T @ np.r_[asset["neck_head"], 1.0])[:3]
    R_neck_counter = (
        rot_axis((0.0, 0.0, 1.0), float(torso_yaw) * float(syn["torso_yaw_neck_counter"]))
        @ rot_axis((0.0, 1.0, 0.0), float(side_lean) * float(syn["side_lean_neck_counter"]))
        @ rot_axis((1.0, 0.0, 0.0), -float(forward_pitch) * float(syn["forward_pitch_neck_counter"]))
    )
    D_neck = about(T[:3, :3] @ R_neck_counter @ T[:3, :3].T, neck_head)
    T_neck = D_neck @ T
    M_neck_local = np.linalg.inv(T @ asset["neck_pre"]) @ (T_neck @ asset["neck_world"])
    spine_quats[3] = _mat3_to_quat(M_neck_local[:3, :3])

    # Independent L/R single-shoulder (collarbone) rotation + subtle forward-lean shrug
    shoulder_pre = {}
    collar_quats = {}
    for h, c_val, sign in (("L", float(collar_L), -1.0), ("R", float(collar_R), 1.0)):
        # Protraction swings shoulder forward (+Y around Z: +sign*deg) + slight upward lift (+shrug + lift_ratio*c_val)
        c_head = asset[f"collar_head_{h}"]
        c_pre = asset[f"collar_pre_{h}"]
        c_w0 = asset[f"collar_world_{h}"]
        s_ref = asset[f"shoulder_ref_{h}"]

        # In chest frame (before T):
        # Right collarbone points along +X; turning around +Z by +c moves shoulder forward (+Y),
        # turning around +Y by -lift raises shoulder (+Z).
        # Left collarbone points along -X; turning around +Z by -c moves shoulder forward (+Y),
        # turning around +Y by +lift raises shoulder (+Z).
        yaw_c = sign * c_val
        lift_c = -sign * (shrug + lift_ratio * max(0.0, c_val))
        R_c = rot_axis((0.0, 0.0, 1.0), yaw_c) @ rot_axis((0.0, 1.0, 0.0), lift_c)
        D_c_rest = about(R_c, c_head)

        # Parent of collarbone moved by T (upper chest)
        M_c_local = np.linalg.inv(c_pre) @ (D_c_rest @ c_w0)
        collar_quats[h] = _mat3_to_quat(M_c_local[:3, :3])
        shoulder_pre[h] = T @ D_c_rest @ s_ref

    return {
        "seg_transforms": seg_transforms,  # list of 3 (4,4) matrices
        "chest_transform": T,
        "spine_quats": spine_quats,        # (4, 4)
        "collar_quats": collar_quats,      # {'L': (4,), 'R': (4,)}
        "shoulder_pre": shoulder_pre,      # {'L': (4,4), 'R': (4,4)}
    }


def elbow_from_swivel(
    shoulder: np.ndarray,
    wrist: np.ndarray,
    l1: float,
    l2: float,
    side: float,
    phi_deg: float,
) -> tuple[np.ndarray, float, float]:
    """Exact analytic 2-link arm IK on the elbow circle.

    Returns (elbow_world, dist, elbow_flex_deg).
    phi_deg = 0 corresponds to natural straight-down hang of the elbow.
    """
    d_vec = wrist - shoulder
    dist = float(np.linalg.norm(d_vec))
    u = d_vec / max(dist, 1e-9)
    legal_d = float(np.clip(dist, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
    a = (l1 * l1 - l2 * l2 + legal_d * legal_d) / (2.0 * legal_d)
    r = math.sqrt(max(0.0, l1 * l1 - a * a))

    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    t = down - u * float(np.dot(down, u))
    if float(np.linalg.norm(t)) < 0.01:
        alt = np.array([side, 0.0, 0.0], dtype=np.float64)
        t = alt - u * float(np.dot(alt, u))
    t /= max(float(np.linalg.norm(t)), 1e-9)
    # Orient v so +phi swings elbow OUTWARD (away from torso midline)
    v = np.cross(u, t)
    if float(v[0] * side) < 0.0:
        v = -v

    rad = math.radians(float(phi_deg))
    elbow = shoulder + a * u + r * (math.cos(rad) * t + math.sin(rad) * v)
    cos_flex = (l1 * l1 + l2 * l2 - legal_d * legal_d) / (2.0 * l1 * l2)
    flex_deg = math.degrees(math.acos(float(np.clip(cos_flex, -1.0, 1.0))))
    return elbow, dist, flex_deg


def deform_trunk_points(asset: dict[str, np.ndarray], seg_transforms: list[np.ndarray]) -> np.ndarray:
    """Transform the 3-segment deformable trunk cloud into world coordinates."""
    pts_local = asset["trunk_pts_local"]  # (M, 3)
    seg_ids = asset["trunk_seg_ids"]      # (M,)
    heads = asset["spine_heads"]          # (3, 3)
    s_w0 = asset["spine_world"]           # (3, 4, 4)

    out = np.empty_like(pts_local, dtype=np.float64)
    for seg_id in range(3):
        mask = seg_ids == seg_id
        if not np.any(mask):
            continue
        M0 = s_w0[seg_id]
        R0 = M0[:3, :3] / np.maximum(np.linalg.norm(M0[:3, :3], axis=0, keepdims=True), 1e-12)
        p_rest = pts_local[mask] @ R0.T + heads[seg_id]
        T = seg_transforms[seg_id]
        out[mask] = p_rest @ T[:3, :3].T + T[:3, 3]
    return out


# Dense arm collision sampling fractions (16 points per arm, ~20 mm spacing — impossible to slip through slices)
ARM_T_UPPER = np.linspace(0.30, 1.00, 8, dtype=np.float64)
ARM_T_FORE = np.linspace(0.05, 0.92, 8, dtype=np.float64)


class SolidTorsoSDF:
    """Exact 3-segment rigid-frame solid 2D-slice convex-hull Signed Distance Field.

    Fixes the hollow-shell distance bug completely: any arm point deep inside the chest/waist
    evaluates to a large NEGATIVE signed distance (e.g. -115 mm) instead of positive distance
    to the outer skin shell. Because each spine segment moves rigidly, the 2D convex hull
    half-spaces are precomputed ONCE in each segment's rest frame and queried by inverse rigid transform.
    """

    def __init__(
        self,
        slice_seg_id: np.ndarray,
        slice_z0: np.ndarray,
        slice_z1: np.ndarray,
        slice_eq: np.ndarray,
    ) -> None:
        self.slice_seg_id = slice_seg_id  # (S,) int64
        self.slice_z0 = slice_z0          # (S,) float64
        self.slice_z1 = slice_z1          # (S,) float64
        self.slice_eq = slice_eq          # (S, P, 3) float64: [nx, ny, c], <= 0 inside

    @classmethod
    def from_asset(cls, asset: dict[str, np.ndarray], dz_m: float = 0.028) -> "SolidTorsoSDF":
        from scipy.spatial import ConvexHull

        pts_local = asset["trunk_pts_local"]
        seg_ids = asset["trunk_seg_ids"]
        heads = asset["spine_heads"]
        s_w0 = asset["spine_world"]

        raw_slices: list[tuple[int, float, float, np.ndarray]] = []
        max_planes = 0
        for seg_id in range(3):
            m = seg_ids == seg_id
            if not np.any(m):
                continue
            M0 = s_w0[seg_id]
            R0 = M0[:3, :3] / np.maximum(np.linalg.norm(M0[:3, :3], axis=0, keepdims=True), 1e-12)
            p_rest = pts_local[m] @ R0.T + heads[seg_id]
            zmin, zmax = float(p_rest[:, 2].min()), float(p_rest[:, 2].max())
            n_sl = max(2, int(math.ceil((zmax - zmin) / dz_m)))
            edges = np.linspace(zmin, zmax, n_sl + 1)
            for k in range(n_sl):
                z0, z1 = float(edges[k]), float(edges[k + 1])
                sub = p_rest[(p_rest[:, 2] >= z0 - 0.010) & (p_rest[:, 2] <= z1 + 0.010), :2]
                if len(sub) < 4:
                    continue
                hull = ConvexHull(sub)
                eq = np.asarray(hull.equations, dtype=np.float64)
                raw_slices.append((seg_id, z0, z1, eq))
                max_planes = max(max_planes, len(eq))

        S = len(raw_slices)
        s_seg = np.empty(S, dtype=np.int64)
        s_z0 = np.empty(S, dtype=np.float64)
        s_z1 = np.empty(S, dtype=np.float64)
        s_eq = np.empty((S, max_planes, 3), dtype=np.float64)
        for i, (seg_id, z0, z1, eq) in enumerate(raw_slices):
            s_seg[i] = seg_id
            s_z0[i] = z0
            s_z1[i] = z1
            p_len = len(eq)
            s_eq[i, :p_len] = eq
            if p_len < max_planes:
                # Pad with first plane so max over P is mathematically exact without masking
                s_eq[i, p_len:] = eq[0]
        return cls(s_seg, s_z0, s_z1, s_eq)

    def points_signed_distance(self, seg_transforms: list[np.ndarray], pts_world: np.ndarray) -> np.ndarray:
        """Return exact minimum solid signed distance (m) from each world point (K, 3) to the 3-segment torso."""
        # Map query points into each of the 3 spine segments' rest-world frames via inverse rigid transform
        p_seg = np.empty((3, len(pts_world), 3), dtype=np.float64)
        for seg_id in range(3):
            T = seg_transforms[seg_id]
            p_seg[seg_id] = (pts_world - T[:3, 3][None, :]) @ T[:3, :3]

        # Gather per-slice local points: (S, K, 3)
        p_sl = p_seg[self.slice_seg_id]
        # Half-space signed distance in XY: (S, K, P) -> max over P -> (S, K)
        sd_xy = (
            p_sl[:, :, 0:1] * self.slice_eq[:, None, :, 0]
            + p_sl[:, :, 1:2] * self.slice_eq[:, None, :, 1]
            + self.slice_eq[:, None, :, 2]
        ).max(axis=2)
        dz = np.maximum(0.0, np.maximum(self.slice_z0[:, None] - p_sl[:, :, 2], p_sl[:, :, 2] - self.slice_z1[:, None]))
        inside_xy = sd_xy <= 0.0
        inside_z = dz == 0.0
        sd = np.where(
            inside_xy & inside_z,
            sd_xy,
            np.where(inside_xy, dz, np.where(inside_z, sd_xy, np.hypot(sd_xy, dz))),
        )
        return sd.min(axis=0)

    def arm_clearance_m(
        self,
        seg_transforms: list[np.ndarray],
        shoulder: np.ndarray,
        elbow: np.ndarray,
        wrist: np.ndarray,
        r_upper: float,
        r_fore: float,
    ) -> float:
        """Exact minimum solid clearance (m) along the entire upper arm + forearm capsule."""
        pts = np.vstack([
            shoulder[None, :] + ARM_T_UPPER[:, None] * (elbow - shoulder)[None, :],
            elbow[None, :] + ARM_T_FORE[:, None] * (wrist - elbow)[None, :],
        ])
        rads = np.empty(len(pts), dtype=np.float64)
        rads[:len(ARM_T_UPPER)] = r_upper
        rads[len(ARM_T_UPPER):] = r_fore
        sd = self.points_signed_distance(seg_transforms, pts)
        return float((sd - rads).min())
