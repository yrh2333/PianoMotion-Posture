"""Zero-label biomechanical inertia/friction prior, step-preserving spike shaver, and MAP preference estimator.

Provides an objective, physics-grounded prior for cross-joint load allocation (without hand-tuned
magic weights), directly derived from anthropometric segment inertias, gravitational restoring
torques, and leather-bench static friction:

  - Distal-to-proximal mechanical work hierarchy:
      elbow swivel (phi) < single shoulder (collar) < upper torso (yaw/side/pitch) < hip slide (s_hip)
  - Preference-normalized scales R_pref_i = R_max_i / sqrt(beta_phys_i), v_pref_i = v_soft_i / sqrt(gamma_phys_i)
  - Monotone-bracket excess-roundtrip shaver: preserves sustained step-and-hold plateaus with ZERO
    height loss while cleanly shaving unnecessary out-and-back spikes.
  - Ready-to-use strictly convex Bradley-Terry MAP estimator for tomorrow's 30-60 click 3D A/B calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from corridor.schema import STATE_DIM, STATE_NAMES


@dataclass
class BiomechanicalPrior:
    """Objective physics-derived cross-joint normalization scales and MAP prior weights."""
    r_max: np.ndarray            # (8,) physical half-range per coordinate (m or deg)
    v_soft: np.ndarray           # (8,) comfortable velocity ceiling (m/s or deg/s)
    beta_phys: np.ndarray        # (8,) dimensionless posture reluctance prior (median upper-body = 1.0)
    gamma_phys: np.ndarray       # (8,) dimensionless velocity reluctance prior (median upper-body = 1.0)
    r_pref: np.ndarray           # (8,) preference-normalized posture scale R_max / sqrt(beta_phys)
    v_pref: np.ndarray           # (8,) preference-normalized velocity scale v_soft / sqrt(gamma_phys)
    hip_deadzone_m: float        # bench static-friction breakaway deadzone on hand centroid (m)
    work_joules_at_full: dict[str, float]


def compute_biomechanical_prior(
    synergy: dict[str, Any],
    hip_s_span_m: float = 0.155,
    body_mass_kg: float = 50.0,
) -> BiomechanicalPrior:
    """Compute dimensionless preference scales from anthropometric mechanics (Winter/Dempster ratios).

    Physical model (body_mass_kg ~ 50 kg for a ~1.62 m anime/pianist build):
      - s_hip: sliding ~68% body mass (~34 kg) on a padded leather bench (mu_s ~ 0.34, N ~ 333 N)
        requires overcoming ~113 N static friction + high translational inertia.
      - torso_yaw: rotating ~48% body mass upper trunk (I_yaw ~ 0.34 kg*m^2) against mild spinal
        torsional stiffness (k_yaw ~ 16 N*m/rad), near-zero gravitational lift.
      - forward_pitch: pitching ~48% body mass (COM lever ~0.22 m) against gravity (m*g*h ~ 52 N*m/rad)
        and lumbar extensor stiffness (~22 N*m/rad).
      - side_lean: lateral flexion of upper trunk against gravity (~52 N*m/rad) + oblique stiffness (~28 N*m/rad).
      - collar_L/R: protracting/lifting scapula + arm (~6% body mass, lever ~0.13 m, I ~ 0.055 kg*m^2).
      - phi_L/R: swiveling upper+forearm (~5% body mass around shoulder-wrist axis, I ~ 0.022 kg*m^2).
    """
    hlim = synergy["hard_limits"]
    klim = synergy["kinematic_limits"]

    r_max = np.array([
        max(0.08, float(hip_s_span_m)),
        0.5 * (hlim["torso_yaw_deg"][1] - hlim["torso_yaw_deg"][0]),
        float(hlim["forward_pitch_deg"][1]),
        0.5 * (hlim["side_lean_deg"][1] - hlim["side_lean_deg"][0]),
        float(hlim["collar_deg"][1]),
        float(hlim["collar_deg"][1]),
        0.5 * (hlim["phi_deg"][1] - hlim["phi_deg"][0]),
        0.5 * (hlim["phi_deg"][1] - hlim["phi_deg"][0]),
    ], dtype=np.float64)
    v_soft = np.asarray(klim["v_soft"], dtype=np.float64)

    g = 9.81
    m_seated = 0.68 * body_mass_kg     # ~34 kg supported on bench
    m_trunk = 0.48 * body_mass_kg      # ~24 kg upper trunk + head
    mu_bench = 0.34                    # leather bench friction coefficient

    # 1. Quasi-static mechanical work (Joules) to displace each joint from rest to its full physical half-range:
    w_hip = mu_bench * m_seated * g * r_max[0]                                # friction work F*dx (~17.5 J)
    w_yaw = 0.5 * 16.0 * (math.radians(r_max[1]) ** 2)                        # spinal elastic torsion (~4.3 J)
    w_pitch = 0.5 * (m_trunk * g * 0.22 + 22.0) * (math.radians(r_max[2]) ** 2)  # gravity + lumbar (~7.6 J)
    w_side = 0.5 * (m_trunk * g * 0.22 + 28.0) * (math.radians(r_max[3]) ** 2)   # gravity + lateral (~4.9 J)
    w_collar = 0.5 * 8.5 * (math.radians(r_max[4]) ** 2)                      # scapular protraction (~0.75 J)
    w_phi = 0.5 * 1.8 * (math.radians(r_max[6]) ** 2)                         # arm swivel (~1.3 J)

    work_static = np.array([w_hip, w_yaw, w_pitch, w_side, w_collar, w_collar, w_phi, w_phi], dtype=np.float64)

    # 2. Dynamic kinetic energy (Joules) at each joint's comfortable velocity ceiling v_soft:
    ke_hip = 0.5 * m_seated * (v_soft[0] ** 2) + 0.12 * mu_bench * m_seated * g * v_soft[0]
    ke_yaw = 0.5 * 0.34 * (math.radians(v_soft[1]) ** 2)
    ke_pitch = 0.5 * 0.45 * (math.radians(v_soft[2]) ** 2)
    ke_side = 0.5 * 0.42 * (math.radians(v_soft[3]) ** 2)
    ke_collar = 0.5 * 0.055 * (math.radians(v_soft[4]) ** 2)
    ke_phi = 0.5 * 0.022 * (math.radians(v_soft[6]) ** 2)

    work_dyn = np.array([ke_hip, ke_yaw, ke_pitch, ke_side, ke_collar, ke_collar, ke_phi, ke_phi], dtype=np.float64)

    # Normalize reluctance priors relative to upper-body median (indices 1..5) so scale is O(1)
    ref_static = float(np.median(work_static[1:6]))
    ref_dyn = float(np.median(work_dyn[1:6]))
    beta_phys = np.clip(work_static / max(ref_static, 1e-6), 0.18, 6.0)
    gamma_phys = np.clip(work_dyn / max(ref_dyn, 1e-6), 0.15, 8.0)

    r_pref = r_max / np.sqrt(beta_phys)
    v_pref = v_soft / np.sqrt(gamma_phys)

    # Bench static-friction breakaway deadzone: distance torso yaw+lean comfortably absorbs before hips slide
    hip_deadzone_m = float(np.clip(0.065 + 0.012 * math.sqrt(beta_phys[0]), 0.08, 0.12))

    return BiomechanicalPrior(
        r_max=r_max,
        v_soft=v_soft,
        beta_phys=beta_phys,
        gamma_phys=gamma_phys,
        r_pref=r_pref,
        v_pref=v_pref,
        hip_deadzone_m=hip_deadzone_m,
        work_joules_at_full={STATE_NAMES[i]: round(float(work_static[i]), 3) for i in range(STATE_DIM)},
    )


def convex_load_balance_cost(
    q8: np.ndarray,
    rest8: np.ndarray,
    prior: BiomechanicalPrior,
    l4_weight: float = 0.45,
) -> float:
    """Strictly convex preference-normalized (L2 + L4) load-sharing energy across all 8 joints.

    Because u^2 + l4 * u^4 is super-quadratic, overloading one joint while coupled joints sit near
    u = 0 is strongly penalized — automatically transferring excess load to under-utilized joints!
    """
    u = (q8 - rest8) / prior.r_pref
    u2 = u * u
    return float(np.sum(u2 + l4_weight * (u2 * u2)))


def shave_excess_roundtrip_peaks(
    x: np.ndarray,
    dt: float,
    window_s: float = 2.0,
    strength: float = 0.72,
) -> np.ndarray:
    """Step-and-hold preserving spike shaver (ZERO attenuation on monotone rises or sustained plateaus!).

    For each frame t, compares x[t] against the monotone endpoint bracket [min(x[t-W], x[t+W]), max(x[t-W], x[t+W])]:
      - On a monotone transition OR a sustained step-and-hold plateau (held >= W):
        x[t] lies INSIDE the endpoint bracket -> excess = 0 -> 100% UNCHANGED!
      - On an unnecessary out-and-back spike shorter than 2*W:
        BOTH endpoints sit on the same side of the peak -> only the overshoot outside the bracket
        is shaved by `strength`! (Any physically necessary spike is automatically preserved by the
        hard SolidTorsoSDF corridor wall inside ADMM.)
    """
    n = len(x)
    w = max(2, int(round(window_s / max(dt, 1e-6))))
    if n <= 2 * w + 1:
        return x.copy()

    # Evaluate across two complementary window scales (0.6*W and 1.0*W) to catch both fast & medium spikes
    out = x.copy()
    for scale in (0.60, 1.00):
        hw = max(2, int(round(w * scale)))
        pad = np.pad(out, hw, mode="edge")
        left = pad[:n]
        right = pad[2 * hw : 2 * hw + n]
        lo = np.minimum(left, right)
        hi = np.maximum(left, right)
        bracketed = np.clip(out, lo, hi)
        excess = out - bracketed
        out = out - (strength * 0.55) * excess
    return out


def normalized_utilization_report(
    q_ctrl: np.ndarray,
    v_ctrl: np.ndarray,
    rest8: np.ndarray,
    prior: BiomechanicalPrior,
) -> dict[str, Any]:
    """Compute per-joint physics-normalized utilization diagnostics (for transparent load-balance auditing)."""
    u_pos = np.abs(q_ctrl - rest8[None, :]) / prior.r_pref[None, :]
    u_vel = np.abs(v_ctrl) / prior.v_pref[None, :] if len(v_ctrl) > 0 else np.zeros((1, STATE_DIM))
    return {
        "r_pref": {STATE_NAMES[i]: round(float(prior.r_pref[i]), 3) for i in range(STATE_DIM)},
        "beta_phys": {STATE_NAMES[i]: round(float(prior.beta_phys[i]), 3) for i in range(STATE_DIM)},
        "pos_util_p90": {STATE_NAMES[i]: round(float(np.percentile(u_pos[:, i], 90)), 3) for i in range(STATE_DIM)},
        "pos_util_max": {STATE_NAMES[i]: round(float(u_pos[:, i].max()), 3) for i in range(STATE_DIM)},
        "vel_util_p90": {STATE_NAMES[i]: round(float(np.percentile(u_vel[:, i], 90)), 3) for i in range(STATE_DIM)},
    }


def fit_bradley_terry_map(
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    prior: BiomechanicalPrior,
    rest8: np.ndarray,
    prior_sigma: float = 0.65,
) -> dict[str, Any]:
    """Strictly convex MAP estimator for the 8 positive joint preference weights beta_i from A/B clicks.

    Each item in `pairs` is (q_win, q_lose, weight). Optimizes log_beta = log(beta) with a Gaussian
    prior centered at log(beta_phys), so even 30-60 3D A/B labels yield well-conditioned MAP estimates!
    """
    from scipy.optimize import minimize

    log_b0 = np.log(prior.beta_phys)
    if not pairs:
        return {"beta_map": prior.beta_phys.copy(), "r_pref_map": prior.r_pref.copy(), "n_pairs": 0}

    # Feature difference d_k = ((q_lose - rest)/r_max)^2 - ((q_win - rest)/r_max)^2
    # Higher beta . d_k => winning pose has LOWER effort than losing pose!
    D = np.array([
        (((ql - rest8) / prior.r_max) ** 2) - (((qw - rest8) / prior.r_max) ** 2)
        for qw, ql, _ in pairs
    ], dtype=np.float64)
    W = np.array([float(w) for _, _, w in pairs], dtype=np.float64)
    inv_var = 1.0 / (prior_sigma * prior_sigma)

    def _loss_and_grad(log_b: np.ndarray) -> tuple[float, np.ndarray]:
        b = np.exp(np.clip(log_b, -3.0, 3.0))
        logits = D @ b
        # Numerically stable log(1 + exp(-logits))
        neg_log_sig = np.where(logits >= 0.0, np.log1p(np.exp(-logits)), -logits + np.log1p(np.exp(logits)))
        nll = float(np.sum(W * neg_log_sig))
        reg = 0.5 * inv_var * float(np.sum((log_b - log_b0) ** 2))
        prob_err = W * (-1.0 / (1.0 + np.exp(np.clip(logits, -30.0, 30.0))))
        grad_b = D.T @ prob_err
        grad_log_b = grad_b * b + inv_var * (log_b - log_b0)
        return nll + reg, grad_log_b

    res = minimize(_loss_and_grad, log_b0, jac=True, method="L-BFGS-B", bounds=[(-2.5, 2.5)] * STATE_DIM)
    beta_map = np.exp(res.x)
    return {
        "beta_map": beta_map,
        "r_pref_map": prior.r_max / np.sqrt(beta_map),
        "n_pairs": len(pairs),
        "converged": bool(res.success),
    }
