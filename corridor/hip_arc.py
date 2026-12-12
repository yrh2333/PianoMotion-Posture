"""Pedal-anchored natural knee-angle hip posture arc & per-frame 2-bone leg FK solver.

Pure NumPy — zero bpy dependency.
Computes the legal bench-plane hip region constrained by:
  1. Right foot firmly planted on the sustain pedal (including full depression travel);
  2. Left foot planted naturally on the floor;
  3. Natural thigh-shin knee angle bounds [knee_min, knee_max] on both legs;
  4. Hips inside bench seat bounds with edge safety margin;
  5. Knees/thighs clear under the piano keybed and non-crossing.
Extracts a smooth 1D natural hip posture arc parameterized by arc length s (m),
plus exact 2-bone leg FK quaternions for Blender animation under arbitrary hip slides.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from corridor.schema import HipArcData, load_json


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix rotating unit vector u -> unit vector v."""
    u = _unit(u)
    v = _unit(v)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _unit(np.cross(u, ortho))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    k = axis / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _mat3_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to (w, x, y, z) quaternion."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def solve_knee_point(hip: np.ndarray, ankle: np.ndarray, l_thigh: float, l_shin: float, pole: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Analytic 2-bone leg IK: returns (knee_world, interior_knee_angle_deg) or None if unreachable."""
    vec = ankle - hip
    d = float(np.linalg.norm(vec))
    if d <= abs(l_thigh - l_shin) + 1e-4 or d >= l_thigh + l_shin - 1e-4:
        return None
    u = vec / d
    # Law of cosines: distance along hip->ankle to knee projection
    a = (l_thigh * l_thigh - l_shin * l_shin + d * d) / (2.0 * d)
    h_sq = l_thigh * l_thigh - a * a
    if h_sq <= 0.0:
        return None
    h = math.sqrt(h_sq)
    # Interior knee angle between thigh (K->H) and shin (K->A)
    cos_knee = (l_thigh * l_thigh + l_shin * l_shin - d * d) / (2.0 * l_thigh * l_shin)
    knee_deg = math.degrees(math.acos(float(np.clip(cos_knee, -1.0, 1.0))))
    # Project pole vector orthogonal to hip->ankle
    p_ortho = pole - u * float(np.dot(pole, u))
    if float(np.linalg.norm(p_ortho)) < 1e-6:
        p_ortho = np.array([0.0, 1.0, 0.0]) - u * u[1]
    p_ortho = _unit(p_ortho)
    knee = hip + a * u + h * p_ortho
    return knee, knee_deg


def build_hip_arc(asset: dict[str, np.ndarray], synergy: dict[str, Any]) -> HipArcData:
    """Compute the legal bench-plane hip region and extract the natural 1D hip posture arc."""
    lim = synergy["hard_limits"]
    knee_lo, knee_hi = float(lim["knee_angle_deg"][0]), float(lim["knee_angle_deg"][1])
    bench_margin = float(lim["hip_bench_edge_margin_m"])
    keybed_z = float(asset["keybed_bottom_z"])
    keybed_clear = float(lim["thigh_keybed_clearance_m"])

    hL0, kL0, aL0 = asset["leg_hip_L"], asset["leg_knee_L"], asset["leg_ankle_L"]
    hR0, kR0, aR0 = asset["leg_hip_R"], asset["leg_knee_R"], asset["leg_ankle_R"]
    lt_L, ls_L = float(np.linalg.norm(kL0 - hL0)), float(np.linalg.norm(aL0 - kL0))
    lt_R, ls_R = float(np.linalg.norm(kR0 - hR0)), float(np.linalg.norm(aR0 - kR0))

    # Rest knee angles & natural knee pole vectors (forward + upward)
    pole_L = _unit(kL0 - 0.5 * (hL0 + aL0))
    pole_R = _unit(kR0 - 0.5 * (hR0 + aR0))
    _, kL_rest = solve_knee_point(hL0, aL0, lt_L, ls_L, pole_L)
    _, kR_rest = solve_knee_point(hR0, aR0, lt_R, ls_R, pole_R)

    # Bench X/Y legal displacement bounds for the pelvis center
    bmin, bmax = asset["bench_min"], asset["bench_max"]
    hip_half_w = 0.5 * abs(float(hR0[0] - hL0[0]))
    dx_min = float(bmin[0] + bench_margin + hip_half_w)
    dx_max = float(bmax[0] - bench_margin - hip_half_w)
    hip_y0 = 0.5 * float(hL0[1] + hR0[1])
    dy_min = max(-0.045, float(bmin[1] + 0.05 - hip_y0))
    dy_max = min(+0.035, float(bmax[1] - 0.06 - hip_y0))

    # Also check right foot depressed by 15 mm for pedal press headroom
    aR_press = aR0 + np.array([0.0, 0.0, -0.015])
    # Estimated thigh top skin radius (~65 mm) for keybed clearance
    thigh_radius = 0.065

    dx_grid = np.linspace(dx_min, dx_max, 241)
    dy_grid = np.linspace(dy_min, dy_max, 41)

    arc_xy = []
    arc_kL = []
    arc_kR = []
    for dx in dx_grid:
        best_cost = float("inf")
        best_row = None
        for dy in dy_grid:
            off = np.array([dx, dy, 0.0])
            hL = hL0 + off
            hR = hR0 + off
            resL = solve_knee_point(hL, aL0, lt_L, ls_L, pole_L)
            resR = solve_knee_point(hR, aR0, lt_R, ls_R, pole_R)
            resRp = solve_knee_point(hR, aR_press, lt_R, ls_R, pole_R)
            if resL is None or resR is None or resRp is None:
                continue
            kL, angL = resL
            kR, angR = resR
            _, angRp = resRp
            if not (knee_lo <= angL <= knee_hi and knee_lo <= angR <= knee_hi and knee_lo <= angRp <= knee_hi):
                continue
            # Keep knees separated and below keybed underside
            if kR[0] - kL[0] < 0.09:
                continue
            # Check knee / anterior thigh height when sitting under the keybed (y > key_front - 0.05)
            key_front = float(asset["key_bmin"][1]) - 0.03
            if (kL[1] > key_front and kL[2] + thigh_radius > keybed_z - keybed_clear) or (
                kR[1] > key_front and kR[2] + thigh_radius > keybed_z - keybed_clear
            ):
                # Only reject if it raises above the neutral knee height (respect neutral staged clearance)
                if kL[2] > kL0[2] + 0.012 or kR[2] > kR0[2] + 0.012:
                    continue
            # Natural hip arc objective: preserve comfortable knee angles & avoid excessive forward/back bench drift
            cost = (angR - kR_rest) ** 2 + 0.8 * (angL - kL_rest) ** 2 + (dy / 0.015) ** 2
            if cost < best_cost:
                best_cost = cost
                best_row = (dx, dy, angL, angR)
        if best_row is not None:
            arc_xy.append([best_row[0], best_row[1]])
            arc_kL.append(best_row[2])
            arc_kR.append(best_row[3])

    if len(arc_xy) < 5:
        raise RuntimeError("合法臀部弧线过短或为空，请检查踏板/膝角/琴凳边界。")

    xy = np.asarray(arc_xy, dtype=np.float64)
    kL_arr = np.asarray(arc_kL, dtype=np.float64)
    kR_arr = np.asarray(arc_kR, dtype=np.float64)

    # Smooth dy(dx) gently with a small moving window while anchoring neutral (dx=0 -> dy=0)
    neutral_idx = int(np.argmin(np.abs(xy[:, 0])))
    if len(xy) >= 7:
        ker = np.array([1, 2, 3, 4, 3, 2, 1], dtype=np.float64)
        ker /= ker.sum()
        pad_y = np.pad(xy[:, 1], 3, mode="edge")
        xy[:, 1] = np.convolve(pad_y, ker, mode="valid")
        # Anchor dy=0 cleanly at neutral x=0
        xy[:, 1] -= xy[neutral_idx, 1]

    # Signed arc length s (m): negative to bass (-X), 0 at neutral, positive to treble (+X)
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(ds)])
    s = s_cum - s_cum[neutral_idx]

    return HipArcData(
        s=s,
        xy=xy,
        knee_L_deg=kL_arr,
        knee_R_deg=kR_arr,
        s_min=float(s[0]),
        s_max=float(s[-1]),
        neutral_index=neutral_idx,
    )


def eval_hip_arc(arc: HipArcData, s_val: np.ndarray | float) -> np.ndarray:
    """Evaluate world hip offset (dx, dy, 0) along the arc for scalar or 1D array s_val."""
    s_arr = np.asarray(s_val, dtype=np.float64)
    s_clipped = np.clip(s_arr, arc.s_min, arc.s_max)
    dx = np.interp(s_clipped, arc.s, arc.xy[:, 0])
    dy = np.interp(s_clipped, arc.s, arc.xy[:, 1])
    out = np.stack([dx, dy, np.zeros_like(dx)], axis=-1)
    return out


def save_hip_arc(path: Path, arc: HipArcData) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        s=arc.s,
        xy=arc.xy,
        knee_L_deg=arc.knee_L_deg,
        knee_R_deg=arc.knee_R_deg,
        s_min=np.array(arc.s_min),
        s_max=np.array(arc.s_max),
        neutral_index=np.array(arc.neutral_index),
    )


def load_hip_arc(path: Path) -> HipArcData:
    with np.load(path) as z:
        return HipArcData(
            s=z["s"],
            xy=z["xy"],
            knee_L_deg=z["knee_L_deg"],
            knee_R_deg=z["knee_R_deg"],
            s_min=float(z["s_min"]),
            s_max=float(z["s_max"]),
            neutral_index=int(z["neutral_index"]),
        )


def solve_leg_fk_frames(
    asset: dict[str, np.ndarray],
    hip_offsets: np.ndarray,
    ankle_r_targets: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-frame local rotation quaternions (T, 3, 4) for L and R legs (thigh, shin, ankle)
    so both feet stay planted at their staged world positions while the pelvis slides by hip_offsets (T, 3)."""
    T = len(hip_offsets)
    out: dict[str, np.ndarray] = {}

    for h in ("L", "R"):
        h0 = asset[f"leg_hip_{h}"]
        k0 = asset[f"leg_knee_{h}"]
        a0 = asset[f"leg_ankle_{h}"]
        pre = asset[f"leg_pre_{h}"]      # (3, 4, 4)
        world = asset[f"leg_world_{h}"]  # (3, 4, 4)

        lt = float(np.linalg.norm(k0 - h0))
        ls = float(np.linalg.norm(a0 - k0))
        pole = _unit(k0 - 0.5 * (h0 + a0))

        u_thigh0 = _unit(k0 - h0)
        u_shin0 = _unit(a0 - k0)
        R_thigh_pre_inv = np.linalg.inv(pre[0, :3, :3])
        R_thigh_w0 = world[0, :3, :3]
        R_shin_pre_inv = np.linalg.inv(pre[1, :3, :3])
        R_shin_w0 = world[1, :3, :3]
        R_ankle_pre_inv = np.linalg.inv(pre[2, :3, :3])
        R_ankle_w0 = world[2, :3, :3]

        qs = np.zeros((T, 3, 4), dtype=np.float64)
        for i in range(T):
            hip = h0 + hip_offsets[i]
            ankle = ankle_r_targets[i] if (h == "R" and ankle_r_targets is not None) else a0
            sol = solve_knee_point(hip, ankle, lt, ls, pole)
            if sol is None:
                # Graceful clamp along hip->ankle
                u = _unit(ankle - hip)
                knee = hip + lt * u
            else:
                knee, _ = sol

            # 1. Thigh world delta rotation (aligned with hip->knee)
            R_dt = _rot_between(u_thigh0, _unit(knee - hip))
            # Parent (pelvis) translated rigidly by hip_offsets[i], zero rotation
            qs[i, 0] = _mat3_to_quat(R_thigh_pre_inv @ R_dt @ R_thigh_w0)

            # 2. Shin world delta rotation (aligned with knee->ankle), relative to rotated thigh
            R_ds = _rot_between(u_shin0, _unit(ankle - knee))
            R_shin_rel = R_dt.T @ R_ds
            qs[i, 1] = _mat3_to_quat(R_shin_pre_inv @ R_shin_rel @ R_shin_w0)

            # 3. Ankle counter-rotation to keep the foot flat in world space
            R_ankle_rel = R_ds.T
            qs[i, 2] = _mat3_to_quat(R_ankle_pre_inv @ R_ankle_rel @ R_ankle_w0)

        out[h] = qs
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    asset = dict(np.load(root / "cache" / "corridor_asset.npz"))
    synergy = load_json(root / "cache" / "rig_synergy.json")
    arc = build_hip_arc(asset, synergy)
    save_hip_arc(root / "cache" / "hip_arc.npz", arc)
    print(
        f"HIP_ARC_BUILT: points={len(arc.s)}, s=[{arc.s_min*1000:+.1f}, {arc.s_max*1000:+.1f}] mm, "
        f"x=[{arc.xy[0,0]*1000:+.1f}, {arc.xy[-1,0]*1000:+.1f}] mm, "
        f"y_range=[{arc.xy[:,1].min()*1000:+.1f}, {arc.xy[:,1].max()*1000:+.1f}] mm, "
        f"knee_L=[{arc.knee_L_deg.min():.1f}, {arc.knee_L_deg.max():.1f}] deg, "
        f"knee_R=[{arc.knee_R_deg.min():.1f}, {arc.knee_R_deg.max():.1f}] deg"
    )
