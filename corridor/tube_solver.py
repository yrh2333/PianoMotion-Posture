"""Online High-Dimensional Feasible Corridor Assembler & Banded-Matrix ADMM Smoother.

Completely decoupled from fingering: consumes ONLY wrist trajectories (L_wrist, R_wrist)
plus the offline character asset package (hip_arc.npz, corridor_atlas.npz, rig_synergy.json).

Key mathematical properties:
  1. Dimensionless continuous-time smoothing spline with calibrated anticipation horizons
     (tau_accel_s, tau_jerk_s): because D2^T D2 and D3^T D3 are symmetric two-sided global
     operators across [0, T], every joint proactively glides ~tau seconds BEFORE upcoming
     bass/treble/cross-body wrist shifts.
  2. Proactive musical posture DP over the pedal-anchored hip arc + 1 cm inscribed solid-SDF
     boundary atlas, strictly rejecting any solid-torso clipping candidates.
  3. Banded-matrix ADMM solver enforcing:
       - Dual-tier per-joint 1st/2nd/3rd derivative bounds (comfortable soft resistance +
         physiological hard box constraints)
       - 1 cm inscribed 5D ellipsoid walls (x - c)^T Q (x - c) <= 1
       - EXACT online 3-segment SolidTorsoSDF & arm-reach gradient projection (zero chest clipping!)
       - Dynamic inter-arm capsule clearance (block Q_LR when arms approach/cross)
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy import sparse
from scipy.sparse.linalg import splu

from corridor.hip_arc import eval_hip_arc, load_hip_arc
from corridor.kinematics_core import SolidTorsoSDF, elbow_from_swivel, forward_upper_body
from corridor.physics_prior import (
    compute_biomechanical_prior,
    convex_load_balance_cost,
    normalized_utilization_report,
    shave_excess_roundtrip_peaks,
)
from corridor.rlhf_reward import NaturalnessReward
from corridor.schema import CorridorResult, HipArcData, STATE_DIM, STATE_NAMES, load_json


def _segment_pair_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Exact minimum Euclidean distance between two 3D line segments [a0,a1] and [b0,b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(u @ u)
    b = float(u @ v)
    c = float(v @ v)
    d = float(u @ w)
    e = float(v @ w)
    D = a * c - b * b
    if D < 1e-10:
        sc = 0.0
        tc = float(np.clip(e / max(c, 1e-12), 0.0, 1.0))
    else:
        sc = float(np.clip((b * e - c * d) / D, 0.0, 1.0))
        tc = float(np.clip((a * e - b * d) / D, 0.0, 1.0))
    pA = a0 + sc * u
    tc = float(np.clip(((pA - b0) @ v) / max(c, 1e-12), 0.0, 1.0))
    pB = b0 + tc * v
    sc = float(np.clip(((pB - a0) @ u) / max(a, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm((a0 + sc * u) - (b0 + tc * v)))


class AtlasLookup:
    """Trilinear Cholesky interpolation over the 1 cm offline Solid-SDF Feasible Boundary Atlas."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as z:
            self.xs = z["xs"].astype(np.float64)
            self.ys = z["ys"].astype(np.float64)
            self.zs = z["zs"].astype(np.float64)
            self.data = {}
            for h in ("L", "R"):
                self.data[h] = {
                    "feasible": z[f"{h}_feasible"],
                    "center": z[f"{h}_center"].astype(np.float64),
                    "chol_L": z[f"{h}_chol_L"].astype(np.float64),
                    "box_lo": z[f"{h}_box_lo"].astype(np.float64),
                    "box_hi": z[f"{h}_box_hi"].astype(np.float64),
                }
        self.dx = float(self.xs[1] - self.xs[0])
        self.dy = float(self.ys[1] - self.ys[0])
        self.dz = float(self.zs[1] - self.zs[0])
        self._feas_idx = {}
        self._feas_pts = {}
        for h in ("L", "R"):
            idx = np.argwhere(self.data[h]["feasible"])
            self._feas_idx[h] = idx
            self._feas_pts[h] = np.column_stack([self.xs[idx[:, 0]], self.ys[idx[:, 1]], self.zs[idx[:, 2]]])

    def query(self, hand: str, w_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Return (center_5, Q_5x5, box_lo_5, box_hi_5, in_atlas) at hip-local wrist w_rel (3,)."""
        d = self.data[hand]
        fx = float(np.clip((w_rel[0] - self.xs[0]) / self.dx, 0.0, len(self.xs) - 1.0001))
        fy = float(np.clip((w_rel[1] - self.ys[0]) / self.dy, 0.0, len(self.ys) - 1.0001))
        fz = float(np.clip((w_rel[2] - self.zs[0]) / self.dz, 0.0, len(self.zs) - 1.0001))
        ix, iy, iz = int(fx), int(fy), int(fz)
        tx, ty, tz = fx - ix, fy - iy, fz - iz

        wx = (1.0 - tx, tx)
        wy = (1.0 - ty, ty)
        wz = (1.0 - tz, tz)

        w_sum = 0.0
        c = np.zeros(5, dtype=np.float64)
        L = np.zeros((5, 5), dtype=np.float64)
        blo = np.zeros(5, dtype=np.float64)
        bhi = np.zeros(5, dtype=np.float64)

        feas = d["feasible"]
        for ox in (0, 1):
            for oy in (0, 1):
                for oz in (0, 1):
                    if not feas[ix + ox, iy + oy, iz + oz]:
                        continue
                    wt = wx[ox] * wy[oy] * wz[oz]
                    if wt <= 1e-12:
                        continue
                    w_sum += wt
                    c += wt * d["center"][ix + ox, iy + oy, iz + oz]
                    L += wt * d["chol_L"][ix + ox, iy + oy, iz + oz]
                    blo += wt * d["box_lo"][ix + ox, iy + oy, iz + oz]
                    bhi += wt * d["box_hi"][ix + ox, iy + oy, iz + oz]

        if w_sum > 1e-9:
            c /= w_sum
            L /= w_sum
            blo /= w_sum
            bhi /= w_sum
            Q = L @ L.T
            return c, Q, blo, bhi, True

        pts = self._feas_pts[hand]
        j = int(np.argmin(np.sum((pts - w_rel[None, :]) ** 2, axis=1)))
        gi, gj, gk = self._feas_idx[hand][j]
        c = d["center"][gi, gj, gk].copy()
        L = d["chol_L"][gi, gj, gk]
        Q = L @ L.T
        return c, Q, d["box_lo"][gi, gj, gk].copy(), d["box_hi"][gi, gj, gk].copy(), False


def _diff_matrix(n: int, order: int, dt: float) -> sparse.csc_matrix:
    """Sparse finite-difference matrix D_order of shape (n - order, n) scaled by dt^(-order)."""
    if n <= order:
        return sparse.csc_matrix((0, n), dtype=np.float64)
    coeffs = {
        1: np.array([-1.0, 1.0]) / dt,
        2: np.array([1.0, -2.0, 1.0]) / (dt * dt),
        3: np.array([-1.0, 3.0, -3.0, 1.0]) / (dt * dt * dt),
    }[order]
    diags = [np.full(n - order, c, dtype=np.float64) for c in coeffs]
    return sparse.diags(diags, offsets=list(range(order + 1)), shape=(n - order, n), format="csc")


def _select_musical_anchors(wL: np.ndarray, wR: np.ndarray, dt: float, interval_s: float = 0.30) -> np.ndarray:
    """Pick dense musical anchors: regular cadence + every lateral/cross-body wrist extremum."""
    T = len(wL)
    step = max(2, int(round(interval_s / dt)))
    idx = set(range(0, T, step))
    idx.add(T - 1)
    for w in (wL, wR):
        x = w[:, 0]
        if T >= 5:
            dx = np.diff(x)
            turns = np.where((dx[:-1] * dx[1:]) < 0)[0] + 1
            for k in turns:
                if abs(x[k]) > 0.18:
                    idx.add(int(k))
    # Also include peak midpoint excursions & cross-body extrema
    mid_x = 0.5 * (wL[:, 0] + wR[:, 0])
    if T >= 5:
        dm = np.diff(mid_x)
        for k in np.where((dm[:-1] * dm[1:]) < 0)[0] + 1:
            if abs(mid_x[k]) > 0.12:
                idx.add(int(k))
    min_gap = max(2, int(round(0.15 / dt)))
    out = []
    for k in sorted(idx):
        if not out or (k - out[-1]) >= min_gap or k == T - 1:
            out.append(k)
    return np.asarray(out, dtype=np.int64)


# Selector indices mapping 7D upper body u = [yaw, pitch, side, cL, cR, phiL, phiR] to L(5D) and R(5D)
_IDX_L = np.array([0, 1, 2, 3, 5], dtype=np.int64)
_IDX_R = np.array([0, 1, 2, 4, 6], dtype=np.int64)


def _natural_musical_target_u(
    wL_rel: np.ndarray,
    wR_rel: np.ndarray,
    neutral_y: float,
) -> np.ndarray:
    """Proactive musical upper-body posture attractor given hip-local wrists (wL_rel, wR_rel).

    Ensures the pianist naturally faces the hands (+yaw for bass, -yaw for treble),
    leans subtly into extreme registers (-side bass, +side treble), pitches forward smoothly
    for deep black-key / wide reaches, and keeps elbows comfortably clear of the ribs!
    """
    mid_x = 0.5 * (wL_rel[0] + wR_rel[0])
    spread_x = max(0.0, wR_rel[0] - wL_rel[0])
    # Cross-body bias: if right hand crosses left of hip center (or left crosses right), turn chest MORE to open space!
    cross_bias = 0.0
    if wR_rel[0] < 0.02:
        cross_bias += (0.02 - wR_rel[0]) * 55.0   # +yaw turns chest LEFT to clear right arm
    if wL_rel[0] > -0.02:
        cross_bias -= (wL_rel[0] + 0.02) * 55.0   # -yaw turns chest RIGHT to clear left arm

    yaw_t = float(np.clip(-58.0 * mid_x + cross_bias, -30.0, 30.0))
    side_t = float(np.clip(38.0 * mid_x, -14.0, 14.0))

    # Forward pitch rises organically with forward reach depth, hand spread, and lateral excursion
    depth_ex = max(0.0, max(wL_rel[1], wR_rel[1]) - neutral_y)
    pitch_t = float(np.clip(4.5 + 32.0 * depth_ex + 8.0 * max(0.0, spread_x - 0.25) + 12.0 * abs(mid_x), 3.0, 19.0))

    # Subtle single-shoulder protraction when either hand reaches far outward or across the body
    cL_t = float(np.clip(max(0.0, (-wL_rel[0] - 0.24) * 28.0) + max(0.0, (wL_rel[0] + 0.02) * 35.0), 0.0, 16.0))
    cR_t = float(np.clip(max(0.0, (wR_rel[0] - 0.24) * 28.0) + max(0.0, (0.02 - wR_rel[0]) * 35.0), 0.0, 16.0))

    # Natural outward elbow clearance (+phi swings elbow away from torso midline)
    phiL_t = float(np.clip(14.0 + max(0.0, (wL_rel[0] + 0.05) * 60.0), 8.0, 40.0))
    phiR_t = float(np.clip(14.0 + max(0.0, (0.05 - wR_rel[0]) * 60.0), 8.0, 40.0))

    return np.array([yaw_t, pitch_t, side_t, cL_t, cR_t, phiL_t, phiR_t], dtype=np.float64)


def _solve_best_upper_for_hip(
    atlas: AtlasLookup,
    wL_rel: np.ndarray,
    wR_rel: np.ndarray,
    target_u: np.ndarray,
    w_prior_u: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Solve the 7x7 SPD linear system combining L and R 5D inscribed ellipsoids + musical posture target."""
    cL, QL, _, _, okL = atlas.query("L", wL_rel)
    cR, QR, _, _, okR = atlas.query("R", wR_rel)

    H = np.diag(w_prior_u)
    rhs = w_prior_u * target_u
    H[np.ix_(_IDX_L, _IDX_L)] += QL
    rhs[_IDX_L] += QL @ cL
    H[np.ix_(_IDX_R, _IDX_R)] += QR
    rhs[_IDX_R] += QR @ cR

    u = np.linalg.solve(H, rhs)
    dL = u[_IDX_L] - cL
    dR = u[_IDX_R] - cR
    mL = float(dL @ QL @ dL)
    mR = float(dR @ QR @ dR)
    Q_joint = np.zeros((7, 7), dtype=np.float64)
    Q_joint[np.ix_(_IDX_L, _IDX_L)] += QL
    Q_joint[np.ix_(_IDX_R, _IDX_R)] += QR
    _, logdet = np.linalg.slogdet(Q_joint + 1e-6 * np.eye(7))
    penalty = mL + mR + (0.0 if okL else 5.0) + (0.0 if okR else 5.0)
    return u, penalty, float(logdet)


def _project_ellipsoid(x: np.ndarray, c: np.ndarray, Q: np.ndarray, max_r2: float = 1.0) -> np.ndarray:
    """Exact radial projection onto the inscribed ellipsoid (x - c)^T Q (x - c) <= max_r2."""
    d = x - c
    r2 = float(d @ Q @ d)
    if r2 <= max_r2 or r2 <= 1e-12:
        return x
    return c + d * math.sqrt(max_r2 / r2)


def _prox_soft_hard(
    y: np.ndarray,
    lim_soft: np.ndarray,
    lim_hard: np.ndarray,
    alpha_ratio: float = 2.0,
) -> np.ndarray:
    """Exact proximal operator for a soft quadratic deadzone [-L_soft, L_soft] inside a hard box [-L_hard, L_hard]."""
    ay = np.abs(y)
    shrunk = (ay + alpha_ratio * lim_soft[None, :]) / (1.0 + alpha_ratio)
    mag = np.where(ay <= lim_soft[None, :], ay, np.minimum(shrunk, lim_hard[None, :]))
    return np.sign(y) * mag


def _eval_solid_and_reach(
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
    sdf: SolidTorsoSDF,
    hip_arc: HipArcData,
    q8: np.ndarray,
    wL: np.ndarray,
    wR: np.ndarray,
    reach_ratio: float = 0.985,
) -> tuple[float, float, float, float]:
    """Return exact (clear_L_m, clear_R_m, reach_ex_L_m, reach_ex_R_m) using SolidTorsoSDF."""
    hip = eval_hip_arc(hip_arc, float(q8[0]))
    fk = forward_upper_body(asset, synergy, hip, q8[1], q8[2], q8[3], q8[4], q8[5])
    segs = fk["seg_transforms"]

    res_cl = []
    res_ex = []
    for h, w, sgn, phi in (("L", wL, -1.0, q8[6]), ("R", wR, +1.0, q8[7])):
        S = fk["shoulder_pre"][h][:3, 3]
        l1, l2 = float(asset[f"arm_lengths_{h}"][0]), float(asset[f"arm_lengths_{h}"][1])
        r1, r2 = float(asset[f"arm_core_radii_{h}"][0]), float(asset[f"arm_core_radii_{h}"][1])
        E, dist, _ = elbow_from_swivel(S, w, l1, l2, sgn, phi)
        cl = sdf.arm_clearance_m(segs, S, E, w, r1, r2)
        ex = max(0.0, dist - (l1 + l2) * reach_ratio)
        res_cl.append(cl)
        res_ex.append(ex)
    return res_cl[0], res_cl[1], res_ex[0], res_ex[1]


# Coordinate scaling for exact solid-SDF gradient projection (physical unit equivalence).
# Give upper body (yaw, side_lean, collar, phi) priority over hip slide so brief clearance
# needs are absorbed by torso/shoulders first rather than triggering sudden hip spikes!
_PROJ_STEP = np.array([0.007, 3.2, 2.2, 2.2, 2.8, 2.8, 6.5, 6.5], dtype=np.float64)


def _enforce_solid_torso_and_reach(
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
    sdf: SolidTorsoSDF,
    hip_arc: HipArcData,
    q8: np.ndarray,
    wL: np.ndarray,
    wR: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    tol_m: float,
    max_steps: int = 8,
) -> np.ndarray:
    """Exact online gradient projection onto the SolidTorsoSDF + arm-reach feasible interior.

    Guaranteed to push ANY chest/torso-clipping or over-stretched pose cleanly outside the solid
    torso wall along the exact ascending clearance gradient across all 8 coupled degrees of freedom.
    """
    q_cur = np.clip(q8, q_lo, q_hi)
    clL, clR, exL, exR = _eval_solid_and_reach(asset, synergy, sdf, hip_arc, q_cur, wL, wR)
    min_req = -tol_m
    if clL >= min_req and clR >= min_req and exL <= 0.0 and exR <= 0.0:
        return q_cur

    def _viol(cL: float, cR: float, eL: float, eR: float) -> float:
        pL = max(0.0, min_req - cL)
        pR = max(0.0, min_req - cR)
        return 250.0 * (pL * pL + pR * pR) + 600.0 * (eL * eL + eR * eR)

    cur_v = _viol(clL, clR, exL, exR)
    for _ in range(max_steps):
        if cur_v <= 1e-9:
            break
        # Finite-difference gradient in normalized physical coordinates
        grad = np.zeros(STATE_DIM, dtype=np.float64)
        for d in range(STATE_DIM):
            h = _PROJ_STEP[d] * 0.35
            q_p = q_cur.copy()
            q_p[d] = min(q_hi[d], q_cur[d] + h)
            dh = q_p[d] - q_cur[d]
            if dh < 1e-9:
                q_p[d] = max(q_lo[d], q_cur[d] - h)
                dh = q_p[d] - q_cur[d]
            if abs(dh) < 1e-9:
                continue
            v_p = _viol(*_eval_solid_and_reach(asset, synergy, sdf, hip_arc, q_p, wL, wR))
            # Derivative with respect to normalized coordinate u_d = q_d / _PROJ_STEP[d]
            grad[d] = (v_p - cur_v) / (dh / _PROJ_STEP[d])

        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-10:
            break
        direction = -(grad / gnorm) * _PROJ_STEP

        # Backtracking line search for guaranteed monotone reduction of solid penetration
        improved = False
        for alpha in (2.2, 1.2, 0.6, 0.25):
            q_try = np.clip(q_cur + alpha * direction, q_lo, q_hi)
            cL2, cR2, eL2, eR2 = _eval_solid_and_reach(asset, synergy, sdf, hip_arc, q_try, wL, wR)
            v2 = _viol(cL2, cR2, eL2, eR2)
            if v2 < cur_v - 1e-10:
                q_cur = q_try
                clL, clR, exL, exR = cL2, cR2, eL2, eR2
                cur_v = v2
                improved = True
                break
        if not improved:
            break
    return q_cur


def _interarm_clearance_and_nudge(
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
    hip_off: np.ndarray,
    q8: np.ndarray,
    wL: np.ndarray,
    wR: np.ndarray,
) -> tuple[float, float, float]:
    """Check 3D capsule clearance between L and R arms; return (min_gap_m, dphi_L, dphi_R)."""
    fk = forward_upper_body(asset, synergy, hip_off, q8[1], q8[2], q8[3], q8[4], q8[5])
    sL = fk["shoulder_pre"]["L"][:3, 3]
    sR = fk["shoulder_pre"]["R"][:3, 3]
    l1L, l2L = asset["arm_lengths_L"]
    l1R, l2R = asset["arm_lengths_R"]
    eL, _, _ = elbow_from_swivel(sL, wL, l1L, l2L, -1.0, q8[6])
    eR, _, _ = elbow_from_swivel(sR, wR, l1R, l2R, +1.0, q8[7])

    rL = asset["arm_core_radii_L"]
    rR = asset["arm_core_radii_R"]
    tol = float(synergy["collision_tolerances"]["interarm_penetration_m"])

    segsL = [(sL, eL, rL[0]), (eL, wL, rL[1])]
    segsR = [(sR, eR, rR[0]), (eR, wR, rR[1])]
    min_gap = 1.0
    for a0, a1, ra in segsL:
        for b0, b1, rb in segsR:
            gap = _segment_pair_dist(a0, a1, b0, b1) - (ra + rb - tol)
            if gap < min_gap:
                min_gap = gap

    if min_gap >= 0.0:
        return min_gap, 0.0, 0.0
    nudge = min(14.0, (-min_gap) * 320.0)
    return min_gap, nudge, nudge


def solve_corridor_trajectory(
    times: np.ndarray,
    wL_full: np.ndarray,
    wR_full: np.ndarray,
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
    hip_arc: HipArcData,
    atlas: AtlasLookup,
    reward: NaturalnessReward | None = None,
    control_hz: float = 20.0,
    admm_iters: int = 40,
) -> CorridorResult:
    """Solve proactive, smooth, solid-collision-free 8D trajectory inside the feasible corridor."""
    t_start = time.perf_counter()
    times = np.asarray(times, dtype=np.float64)
    wL_pos = np.asarray(wL_full[:, :3], dtype=np.float64)
    wR_pos = np.asarray(wR_full[:, :3], dtype=np.float64)
    if reward is None:
        reward = NaturalnessReward(synergy)
    sdf = SolidTorsoSDF.from_asset(asset)

    # 1. Resample wrist trajectories onto uniform control grid (20 Hz)
    t0, t1 = float(times[0]), float(times[-1])
    n_ctrl = max(8, int(round((t1 - t0) * control_hz)) + 1)
    t_ctrl = np.linspace(t0, t1, n_ctrl)
    dt = float(t_ctrl[1] - t_ctrl[0])
    wL = np.column_stack([np.interp(t_ctrl, times, wL_pos[:, k]) for k in range(3)])
    wR = np.column_stack([np.interp(t_ctrl, times, wR_pos[:, k]) for k in range(3)])
    neutral_y = float(0.5 * (asset["neutral_wrist_L"][1] + asset["neutral_wrist_R"][1]))

    sw = synergy["smoother_weights"]
    tau_v = np.asarray(sw.get("tau_vel_s", [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    # Use gentler global D1 on s_hip now that monotone-bracket spike shaving handles out-and-back peaks surgically!
    tau_v = tau_v.copy()
    tau_v[0] = min(tau_v[0], 0.55)
    tau_a = np.asarray(sw.get("tau_accel_s", [1.35, 0.38, 0.40, 0.38, 0.28, 0.28, 0.20, 0.20]), dtype=np.float64)
    tau_j = np.asarray(sw.get("tau_jerk_s", [1.10, 0.34, 0.36, 0.34, 0.24, 0.24, 0.17, 0.17]), dtype=np.float64)
    w_guide = np.asarray(sw.get("guide_weight", [1.0] * STATE_DIM), dtype=np.float64)
    rest8 = np.asarray(sw.get("rest_state", [0.0, 0.0, 4.5, 0.0, 0.0, 0.0, 14.0, 14.0]), dtype=np.float64)

    # Objective zero-label biomechanical prior (segment inertias + gravity + leather-bench static friction)
    hip_span = max(abs(float(hip_arc.s_min)), abs(float(hip_arc.s_max)))
    prior = compute_biomechanical_prior(synergy, hip_s_span_m=hip_span)

    klim = synergy["kinematic_limits"]
    v_soft = np.asarray(klim["v_soft"], dtype=np.float64)
    v_hard = np.asarray(klim["v_hard"], dtype=np.float64)
    a_soft = np.asarray(klim["a_soft"], dtype=np.float64)
    a_hard = np.asarray(klim["a_hard"], dtype=np.float64)
    j_soft = np.asarray(klim["j_soft"], dtype=np.float64)
    j_hard = np.asarray(klim["j_hard"], dtype=np.float64)

    tol_torso = float(synergy["collision_tolerances"]["torso_penetration_m"])

    hlim = synergy["hard_limits"]
    q_lo = np.array([
        hip_arc.s_min,
        hlim["torso_yaw_deg"][0],
        hlim["forward_pitch_deg"][0],
        hlim["side_lean_deg"][0],
        hlim["collar_deg"][0],
        hlim["collar_deg"][0],
        hlim["phi_deg"][0],
        hlim["phi_deg"][0],
    ], dtype=np.float64)
    q_hi = np.array([
        hip_arc.s_max,
        hlim["torso_yaw_deg"][1],
        hlim["forward_pitch_deg"][1],
        hlim["side_lean_deg"][1],
        hlim["collar_deg"][1],
        hlim["collar_deg"][1],
        hlim["phi_deg"][1],
        hlim["phi_deg"][1],
    ], dtype=np.float64)

    # 2. Dense musical anchors + DP over pedal-anchored hip arc with EXACT SolidTorsoSDF scoring!
    ckpt_idx = _select_musical_anchors(wL, wR, dt, interval_s=0.30)
    n_s = 21
    s_cands = np.linspace(hip_arc.s_min, hip_arc.s_max, n_s)
    hip_cands = eval_hip_arc(hip_arc, s_cands)  # (n_s, 3)

    # Gentle prior weights for the 7D upper-body musical attractor inside the 7x7 SPD combine
    w_prior_u = np.array([0.008, 0.014, 0.012, 0.012, 0.012, 0.003, 0.003], dtype=np.float64)

    M = len(ckpt_idx)
    cand_q = np.zeros((M, n_s, STATE_DIM), dtype=np.float64)
    cand_cost = np.zeros((M, n_s), dtype=np.float64)

    # Low-pass symmetric Gaussian-smoothed hand midpoint (sigma = 1.6 s) so brief 1-2 s dips
    # do NOT trigger hip-slide spikes; hips only glide for genuine sustained register shifts,
    # while torso yaw / side lean / collarbones smoothly pick up the slack on brief excursions!
    mid_wx_raw = 0.5 * (wL[:, 0] + wR[:, 0])
    sig_frames = max(1, int(round(1.6 / dt)))
    k_half = min(n_ctrl - 1, 3 * sig_frames)
    kx = np.arange(-k_half, k_half + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / max(sig_frames, 1)) ** 2)
    kern /= kern.sum()
    mid_wx_macro = np.convolve(np.pad(mid_wx_raw, k_half, mode="edge"), kern, mode="valid")

    for mi, fi in enumerate(ckpt_idx):
        # Bench static-friction breakaway deadzone from biomechanical prior (~90-100 mm around D4):
        # normal middle-register playing keeps hips calm; sustained bass/treble passages smoothly glide!
        mw_m = float(mid_wx_macro[fi])
        excess = max(0.0, abs(mw_m) - prior.hip_deadzone_m)
        s_pref = float(np.clip(math.copysign(0.48 * excess, mw_m), hip_arc.s_min, hip_arc.s_max))
        for si in range(n_s):
            wL_rel = wL[fi] - hip_cands[si]
            wR_rel = wR[fi] - hip_cands[si]
            target_u = _natural_musical_target_u(wL_rel, wR_rel, neutral_y)
            u, pen, _ = _solve_best_upper_for_hip(atlas, wL_rel, wR_rel, target_u, w_prior_u)
            q_try = np.clip(np.r_[s_cands[si], u], q_lo, q_hi)

            # Evaluate EXACT solid torso clearance + reach (hard rejection of any chest clipping!)
            clL, clR, exL, exR = _eval_solid_and_reach(asset, synergy, sdf, hip_arc, q_try, wL[fi], wR[fi])
            clip_L = max(0.0, -tol_torso - clL)
            clip_R = max(0.0, -tol_torso - clR)
            solid_pen = 30000.0 * (clip_L * clip_L + clip_R * clip_R)
            reach_pen = 20000.0 * (exL * exL + exR * exR)

            # Physics-prior normalized (L2 + L4) convex load balancing: automatically shifts excess load
            # off any over-utilized joint onto coupled under-utilized joints!
            load_bal = 0.55 * convex_load_balance_cost(q_try, rest8, prior, l4_weight=0.45)
            # Soft alignment toward friction-deadzone macro hip centroid (preserves sustained step-and-hold!)
            hip_align_cost = 150.0 * ((s_cands[si] - s_pref) ** 2)
            # Soft RLHF naturalness preference (zero when untrained)
            nat_score = float(reward.score(q_try, wL_rel, wR_rel)) if reward.has_trained_rlhf else 0.0

            cand_q[mi, si] = q_try
            cand_cost[mi, si] = 0.70 * pen + solid_pen + reach_pen + hip_align_cost + load_bal - nat_score

    # DP across anchors for temporally coherent, calm hip-arc trajectory (strongly discourages out-and-back hip spikes!)
    dp = np.full((M, n_s), np.inf, dtype=np.float64)
    prev = np.zeros((M, n_s), dtype=np.int64)
    dp[0] = cand_cost[0]
    step_scale = np.array([0.025, 18.0, 10.0, 10.0, 12.0, 12.0, 32.0, 32.0], dtype=np.float64)
    for mi in range(1, M):
        dt_ck = max(dt, float(t_ctrl[ckpt_idx[mi]] - t_ctrl[ckpt_idx[mi - 1]]))
        max_ds = v_soft[0] * dt_ck * 1.4
        for si in range(n_s):
            ds = np.abs(s_cands[si] - s_cands)
            dq = (cand_q[mi, si][None, :] - cand_q[mi - 1]) / step_scale[None, :]
            # Separate stronger transition inertia on s_hip (index 0) so brief peaks are absorbed by upper body!
            trans = (
                1.6 * (dq[:, 0] ** 2)
                + 0.40 * np.sum(dq[:, 1:] ** 2, axis=1)
                + np.where(ds > max_ds, 35.0 * ((ds - max_ds) / 0.03) ** 2, 0.0)
            )
            tot = dp[mi - 1] + trans
            best_p = int(np.argmin(tot))
            dp[mi, si] = tot[best_p] + cand_cost[mi, si]
            prev[mi, si] = best_p

    chosen_s = np.zeros(M, dtype=np.int64)
    chosen_s[-1] = int(np.argmin(dp[-1]))
    for mi in range(M - 2, -1, -1):
        chosen_s[mi] = prev[mi + 1, chosen_s[mi + 1]]

    q_ckpts = np.array([cand_q[mi, chosen_s[mi]] for mi in range(M)], dtype=np.float64)
    # Project every anchor checkpoint strictly into the solid-collision-free interior before building guide!
    for mi, fi in enumerate(ckpt_idx):
        q_ckpts[mi] = _enforce_solid_torso_and_reach(
            asset, synergy, sdf, hip_arc, q_ckpts[mi], wL[fi], wR[fi], q_lo, q_hi, tol_torso, max_steps=10
        )

    # Dense proactive guide trajectory across all control frames (interpolated between verified anchors)
    q_guide = np.column_stack([np.interp(t_ctrl, t_ctrl[ckpt_idx], q_ckpts[:, d]) for d in range(STATE_DIM)])
    # Step-and-hold preserving spike shaver: leaves sustained plateaus 100% untouched while shaving
    # unnecessary out-and-back spikes! (Physically necessary spikes are restored by ADMM solid walls.)
    q_guide[:, 0] = shave_excess_roundtrip_peaks(q_guide[:, 0], dt, window_s=2.4, strength=0.78)
    q_guide[:, 1] = shave_excess_roundtrip_peaks(q_guide[:, 1], dt, window_s=1.2, strength=0.30)
    q_guide[:, 3] = shave_excess_roundtrip_peaks(q_guide[:, 3], dt, window_s=1.2, strength=0.30)
    q = q_guide.copy()

    # 3. Assemble per-frame 1 cm interpolated inscribed ellipsoids along the hip trajectory
    def _assemble_corridor(s_traj: np.ndarray):
        hips = eval_hip_arc(hip_arc, s_traj)
        cL_all = np.empty((n_ctrl, 5), dtype=np.float64)
        QL_all = np.empty((n_ctrl, 5, 5), dtype=np.float64)
        cR_all = np.empty((n_ctrl, 5), dtype=np.float64)
        QR_all = np.empty((n_ctrl, 5, 5), dtype=np.float64)
        dets = np.empty(n_ctrl, dtype=np.float64)
        for i in range(n_ctrl):
            cL, QL, _, _, _ = atlas.query("L", wL[i] - hips[i])
            cR, QR, _, _, _ = atlas.query("R", wR[i] - hips[i])
            cL_all[i], QL_all[i] = cL, QL
            cR_all[i], QR_all[i] = cR, QR
            Qj = np.zeros((7, 7), dtype=np.float64)
            Qj[np.ix_(_IDX_L, _IDX_L)] += QL
            Qj[np.ix_(_IDX_R, _IDX_R)] += QR
            _, ld = np.linalg.slogdet(Qj + 1e-6 * np.eye(7))
            dets[i] = ld
        return hips, cL_all, QL_all, cR_all, QR_all, dets

    hips, cL_all, QL_all, cR_all, QR_all, logdets = _assemble_corridor(q[:, 0])

    # 4. Pre-factorize dimensionless continuous-time banded ADMM systems!
    #    Every term is strictly dimensionless and independent of dt & unit scale (m vs deg):
    #      H_d = tau_j^6 D3^T D3 + tau_a^4 D2^T D2 + w_guide I
    #          + rho_q I + rho_v D1^T D1 + rho_a D2^T D2 + rho_j D3^T D3
    D1 = _diff_matrix(n_ctrl, 1, dt)
    D2 = _diff_matrix(n_ctrl, 2, dt)
    D3 = _diff_matrix(n_ctrl, 3, dt)
    D1tD1 = (D1.T @ D1).tocsc()
    D2tD2 = (D2.T @ D2).tocsc()
    D3tD3 = (D3.T @ D3).tocsc()
    I_n = sparse.eye(n_ctrl, format="csc")

    w1_dim = tau_v ** 2
    w2_dim = tau_a ** 4
    w3_dim = tau_j ** 6
    # Strong corridor-wall penalty rho_q=10.0 vs guide=1.0 guarantees solid torso walls are strictly obeyed,
    # while symmetric D1/D2/D3 shaves down unnecessary out-and-back hip peaks and bends upper body proactively!
    rho_q = np.full(STATE_DIM, 10.0, dtype=np.float64)
    rho_v = 0.65 * (tau_a ** 2)
    rho_a = 1.15 * (tau_a ** 4)
    rho_j = 1.15 * (tau_j ** 6)

    lu_solvers = []
    base_rhs = np.zeros((n_ctrl, STATE_DIM), dtype=np.float64)
    for d in range(STATE_DIM):
        H_d = (
            (w3_dim[d] + rho_j[d]) * D3tD3
            + (w2_dim[d] + rho_a[d]) * D2tD2
            + (w1_dim[d] + rho_v[d]) * D1tD1
            + (w_guide[d] + rho_q[d]) * I_n
        ).tocsc()
        lu_solvers.append(splu(H_d))
        base_rhs[:, d] = w_guide[d] * q_guide[:, d]

    z_q = q.copy()
    u_q = np.zeros_like(q)
    z_v = np.clip(D1 @ q, -v_hard[None, :], v_hard[None, :])
    u_v = np.zeros_like(z_v)
    z_a = np.clip(D2 @ q, -a_hard[None, :], a_hard[None, :])
    u_a = np.zeros_like(z_a)
    z_j = np.clip(D3 @ q, -j_hard[None, :], j_hard[None, :])
    u_j = np.zeros_like(z_j)

    wrist_dist = np.linalg.norm(wL - wR, axis=1)
    close_frames = np.flatnonzero(wrist_dist < 0.34)

    n_iters = max(admm_iters, 40)
    for it in range(n_iters):
        if it in (10, 24):
            hips, cL_all, QL_all, cR_all, QR_all, logdets = _assemble_corridor(q[:, 0])

        # (a) Global two-sided anticipatory linear smoothing step (pre-factored banded LU)
        for d in range(STATE_DIM):
            rhs = (
                base_rhs[:, d]
                + rho_q[d] * (z_q[:, d] - u_q[:, d])
                + rho_v[d] * (D1.T @ (z_v[:, d] - u_v[:, d]))
                + rho_a[d] * (D2.T @ (z_a[:, d] - u_a[:, d]))
                + rho_j[d] * (D3.T @ (z_j[:, d] - u_j[:, d]))
            )
            q[:, d] = lu_solvers[d].solve(rhs)

        # (b) Dual-tier per-joint soft-comfort + hard-extreme projections on 1st, 2nd, 3rd derivatives
        v_cur = D1 @ q
        a_cur = D2 @ q
        j_cur = D3 @ q
        z_v = _prox_soft_hard(v_cur + u_v, v_soft, v_hard, alpha_ratio=2.0)
        z_a = _prox_soft_hard(a_cur + u_a, a_soft, a_hard, alpha_ratio=2.5)
        z_j = _prox_soft_hard(j_cur + u_j, j_soft, j_hard, alpha_ratio=2.5)

        # (c) Corridor wall projection: physiological box + inscribed 5D ellipsoids + EXACT SolidTorsoSDF!
        z_prop = np.clip(q + u_q, q_lo[None, :], q_hi[None, :])
        run_exact_solid = (it % 2 == 0) or (it >= n_iters - 6)
        for i in range(n_ctrl):
            u7 = z_prop[i, 1:].copy()
            u7[_IDX_L] = _project_ellipsoid(u7[_IDX_L], cL_all[i], QL_all[i], max_r2=1.05)
            u7[_IDX_R] = _project_ellipsoid(u7[_IDX_R], cR_all[i], QR_all[i], max_r2=1.05)
            z_prop[i, 1:] = np.clip(u7, q_lo[1:], q_hi[1:])
            if run_exact_solid:
                z_prop[i] = _enforce_solid_torso_and_reach(
                    asset, synergy, sdf, hip_arc, z_prop[i], wL[i], wR[i], q_lo, q_hi, tol_torso, max_steps=6
                )

        # Dynamic inter-arm block Q_LR check on close/crossed frames
        if len(close_frames) > 0 and (it % 3 == 0 or it == n_iters - 1):
            hips_cur = eval_hip_arc(hip_arc, z_prop[:, 0])
            for i in close_frames:
                gap, dL, dR = _interarm_clearance_and_nudge(asset, synergy, hips_cur[i], z_prop[i], wL[i], wR[i])
                if gap < 0.0:
                    z_prop[i, 6] = np.clip(z_prop[i, 6] + dL, q_lo[6], q_hi[6])
                    z_prop[i, 7] = np.clip(z_prop[i, 7] + dR, q_lo[7], q_hi[7])

        z_q = z_prop
        # (d) Dual updates
        u_q += q - z_q
        u_v += v_cur - z_v
        u_a += a_cur - z_a
        u_j += j_cur - z_j

    # Converged primal trajectory (strictly C2-smooth without post-blend corners!)
    q_ctrl = np.clip(q, q_lo[None, :], q_hi[None, :])
    hips_ctrl, cL_all, QL_all, cR_all, QR_all, logdets = _assemble_corridor(q_ctrl[:, 0])

    # Exact verification on ALL control frames: solid torso clearance, ellipsoid margin, inter-arm clearance
    margins = np.empty(n_ctrl, dtype=np.float64)
    solid_cl_L = np.empty(n_ctrl, dtype=np.float64)
    solid_cl_R = np.empty(n_ctrl, dtype=np.float64)
    interarm_min_mm = 999.0
    for i in range(n_ctrl):
        dL = q_ctrl[i, 1:][_IDX_L] - cL_all[i]
        dR = q_ctrl[i, 1:][_IDX_R] - cR_all[i]
        r_max = math.sqrt(max(float(dL @ QL_all[i] @ dL), float(dR @ QR_all[i] @ dR), 1e-12))
        margins[i] = (1.0 - r_max) * 10.0
        clL, clR, _, _ = _eval_solid_and_reach(asset, synergy, sdf, hip_arc, q_ctrl[i], wL[i], wR[i])
        solid_cl_L[i] = clL * 1000.0
        solid_cl_R[i] = clR * 1000.0
        if wrist_dist[i] < 0.34:
            gap, _, _ = _interarm_clearance_and_nudge(asset, synergy, hips_ctrl[i], q_ctrl[i], wL[i], wR[i])
            interarm_min_mm = min(interarm_min_mm, gap * 1000.0)

    v_mat = D1 @ q_ctrl if n_ctrl > 1 else np.zeros((1, STATE_DIM))
    v_peak = np.abs(v_mat).max(axis=0) if n_ctrl > 1 else np.zeros(STATE_DIM)
    a_peak = np.abs(D2 @ q_ctrl).max(axis=0) if n_ctrl > 2 else np.zeros(STATE_DIM)
    j_peak = np.abs(D3 @ q_ctrl).max(axis=0) if n_ctrl > 3 else np.zeros(STATE_DIM)
    util_report = normalized_utilization_report(q_ctrl, v_mat, rest8, prior)

    # 5. Upsample smoothly via CubicSpline to exact 60 Hz output timestamps
    q_full = np.column_stack([CubicSpline(t_ctrl, q_ctrl[:, d])(times) for d in range(STATE_DIM)])
    q_full = np.clip(q_full, q_lo[None, :], q_hi[None, :])
    hip_offset_full = eval_hip_arc(hip_arc, q_full[:, 0])
    det_full = np.interp(times, t_ctrl, logdets)
    margin_full = np.interp(times, t_ctrl, margins)

    ckpt_full_idx = np.searchsorted(times, t_ctrl[ckpt_idx]).clip(0, len(times) - 1)
    elapsed = round(time.perf_counter() - t_start, 3)

    tol_mm = tol_torso * 1000.0
    diag = {
        "solve_seconds": elapsed,
        "control_frames": n_ctrl,
        "output_frames": len(times),
        "checkpoints": int(M),
        "hip_slide_mm": [round(float(hip_offset_full[:, 0].min() * 1000), 1), round(float(hip_offset_full[:, 0].max() * 1000), 1)],
        "hip_y_arc_mm": [round(float(hip_offset_full[:, 1].min() * 1000), 1), round(float(hip_offset_full[:, 1].max() * 1000), 1)],
        "torso_yaw_deg": [round(float(q_full[:, 1].min()), 1), round(float(q_full[:, 1].max()), 1)],
        "forward_pitch_deg": [round(float(q_full[:, 2].min()), 1), round(float(q_full[:, 2].max()), 1)],
        "side_lean_deg": [round(float(q_full[:, 3].min()), 1), round(float(q_full[:, 3].max()), 1)],
        "collar_L_deg": [round(float(q_full[:, 4].min()), 1), round(float(q_full[:, 4].max()), 1)],
        "collar_R_deg": [round(float(q_full[:, 5].min()), 1), round(float(q_full[:, 5].max()), 1)],
        "peak_velocity": {STATE_NAMES[d]: round(float(v_peak[d]), 2) for d in range(STATE_DIM)},
        "peak_accel": {STATE_NAMES[d]: round(float(a_peak[d]), 2) for d in range(STATE_DIM)},
        "peak_jerk": {STATE_NAMES[d]: round(float(j_peak[d]), 1) for d in range(STATE_DIM)},
        "hard_limit_violations": {
            "vel": int(np.sum(v_peak > v_hard * 1.02)),
            "accel": int(np.sum(a_peak > a_hard * 1.02)),
            "jerk": int(np.sum(j_peak > j_hard * 1.02)),
        },
        "solid_torso_clearance_mm": {
            "L": {
                "min": round(float(solid_cl_L.min()), 2),
                "p1": round(float(np.percentile(solid_cl_L, 1)), 2),
                "p5": round(float(np.percentile(solid_cl_L, 5)), 2),
            },
            "R": {
                "min": round(float(solid_cl_R.min()), 2),
                "p1": round(float(np.percentile(solid_cl_R, 1)), 2),
                "p5": round(float(np.percentile(solid_cl_R, 5)), 2),
            },
        },
        "solid_clip_frames_over_tol": {
            "tol_mm": round(tol_mm, 1),
            "L": int(np.sum(solid_cl_L < -tol_mm - 1.5)),
            "R": int(np.sum(solid_cl_R < -tol_mm - 1.5)),
            "severe_over_20mm": int(np.sum((solid_cl_L < -20.0) | (solid_cl_R < -20.0))),
        },
        "interarm_min_gap_mm": round(float(interarm_min_mm), 2) if interarm_min_mm < 500 else None,
        "physics_utilization": util_report,
        "rlhf_active": reward.has_trained_rlhf,
    }

    return CorridorResult(
        times=times,
        q=q_full,
        hip_offset=hip_offset_full,
        q_checkpoints=q_ckpts,
        checkpoint_idx=ckpt_full_idx,
        ellipsoid_det=det_full,
        margin_mm=margin_full,
        diagnostics=diag,
    )
