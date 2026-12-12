"""Shared data contracts, anatomical synergy matrix B, and physiological bounds.

Pure Python + NumPy (zero bpy, zero torch) so every downstream module stays cleanly decoupled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

# 8-dimensional compact corridor posture vector:
#   q = [s_hip, torso_yaw, forward_pitch, side_lean, collar_L, collar_R, phi_L, phi_R]
# Units: s_hip in metres (arc length along bench hip curve); all angles in degrees.
STATE_NAMES = (
    "s_hip",          # 0: hip arc parameter (m, + = right/treble along bench arc)
    "torso_yaw",      # 1: cooperative waist+chest axial turn (deg, + = turn left/bass around +Z)
    "forward_pitch",  # 2: straight-back multi-waist forward lean + subtle shrug (deg, >= 0)
    "side_lean",      # 3: multi-waist lateral lean (deg, + = lean right/treble)
    "collar_L",       # 4: left single-shoulder protraction/lift (deg)
    "collar_R",       # 5: right single-shoulder protraction/lift (deg)
    "phi_L",          # 6: left elbow swivel angle on IK circle (deg, 0 = natural down hang)
    "phi_R",          # 7: right elbow swivel angle on IK circle (deg, 0 = natural down hang)
)
STATE_DIM = len(STATE_NAMES)

# Block indices matching the tree-structured block-sparse precision matrix Q:
#   [ hip (0) | torso (1,2,3) | left_arm (4,6) | right_arm (5,7) ]
BLOCK_HIP = (0,)
BLOCK_TORSO = (1, 2, 3)
BLOCK_LEFT = (4, 6)
BLOCK_RIGHT = (5, 7)


def default_synergy_config() -> dict[str, Any]:
    """Default anatomical synergy matrix B and physiological bounds for MMD 3-spine rigs."""
    return {
        "schema": "corridor-synergy/1",
        "bones": {
            "slide": "腰",
            "pelvis": "下半身",
            "spine": ["上半身", "上半身3", "上半身2"],
            "neck": "首",
            "head": "頭",
            "collar": {"L": "左肩", "R": "右肩"},
            "arm": {
                "L": {"upper": "左腕", "elbow": "左ひじ", "wrist": "左手首", "twist": "左手捩"},
                "R": {"upper": "右腕", "elbow": "右ひじ", "wrist": "右手首", "twist": "右手捩"},
            },
            "leg": {
                "L": ["左足", "左ひざ", "左足首"],
                "R": ["右足", "右ひざ", "右足首"],
            },
        },
        # Anatomical synergy matrix B: maps macro corridor coordinates -> multi-bone shares.
        # Forward pitch: concentrated in lower waist joints so upper back stays nearly straight,
        # coupled with a subtle natural shoulder shrug.
        # Side lean: distributed smoothly across waist-core segments.
        # Torso yaw: cooperative twist across entire waist + chest.
        "synergy_matrix": {
            "forward_pitch_spine": [0.65, 0.25, 0.10],
            "forward_pitch_shrug_deg_per_deg": 0.18,
            "forward_pitch_neck_counter": -0.55,
            "side_lean_spine": [0.50, 0.35, 0.15],
            "side_lean_neck_counter": -0.75,
            "torso_yaw_spine": [0.25, 0.35, 0.40],
            "torso_yaw_neck_counter": -0.60,
            "collar_lift_ratio": 0.28,  # upward lift component per unit forward protraction
        },
        # Hard physiological limits (anything outside is strictly outside the legal corridor).
        "hard_limits": {
            "torso_yaw_deg": [-42.0, 42.0],
            "forward_pitch_deg": [0.0, 26.0],
            "side_lean_deg": [-20.0, 20.0],
            "collar_deg": [-4.0, 24.0],
            "phi_deg": [-65.0, 75.0],
            "elbow_flex_deg": [22.0, 168.0],
            "upper_arm_down_max_deg": 55.0,
            "elbow_min_z_below_keys_m": 0.045,
            "wrist_lateral_deg": [-35.0, 45.0],
            "wrist_flex_deg": [-50.0, 50.0],
            "knee_angle_deg": [55.0, 135.0],
            "hip_bench_edge_margin_m": 0.065,
            "thigh_keybed_clearance_m": 0.005,
        },
        # Realistic minor model-penetration tolerances (3D MMD sleeves/meshes are not soft human tissue).
        "collision_tolerances": {
            "torso_penetration_m": 0.008,      # up to 8 mm minor sleeve/coat brush allowed; ZERO chest/torso clipping
            "interarm_penetration_m": 0.006,   # up to 6 mm minor sleeve brush between arms allowed
        },
        # Biomechanics-grounded dual-tier kinematic derivative bounds per joint (ordered as STATE_NAMES):
        #   *_soft = comfortable everyday piano-playing ceiling (soft quadratic resistance beyond this)
        #   *_hard = physiological extreme ceiling (strict ADMM hard box constraint)
        # Units: s_hip in m/s, m/s^2, m/s^3; all angular coordinates in deg/s, deg/s^2, deg/s^3.
        "kinematic_limits": {
            "v_soft": [0.06, 40.0, 28.0, 28.0, 35.0, 35.0, 95.0, 95.0],
            "v_hard": [0.14, 95.0, 75.0, 70.0, 90.0, 90.0, 220.0, 220.0],
            "a_soft": [0.18, 120.0, 90.0, 90.0, 110.0, 110.0, 340.0, 340.0],
            "a_hard": [0.50, 290.0, 240.0, 220.0, 280.0, 280.0, 850.0, 850.0],
            "j_soft": [1.0, 600.0, 480.0, 480.0, 600.0, 600.0, 1900.0, 1900.0],
            "j_hard": [3.0, 1600.0, 1400.0, 1300.0, 1800.0, 1800.0, 5500.0, 5500.0],
        },
        # Continuous-time physical anticipation horizons (seconds) for the global non-causal spline smoother.
        # Hip slide uses a calmer macro-phrase timescale + D1 round-trip peak suppression so brief excursions
        # are absorbed by torso yaw / side lean / collarbones rather than darting the hips out and snapping back!
        "smoother_weights": {
            "tau_vel_s":   [0.95, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            "tau_accel_s": [1.35, 0.38, 0.40, 0.38, 0.28, 0.28, 0.20, 0.20],
            "tau_jerk_s":  [1.10, 0.34, 0.36, 0.34, 0.24, 0.24, 0.17, 0.17],
            "guide_weight": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "rest_state":  [0.0, 0.0, 4.5, 0.0, 0.0, 0.0, 14.0, 14.0],
            # Legacy fallback keys (kept for RLHF / diagnostic compatibility)
            "comfort":     [2.5, 0.002, 0.006, 0.006, 0.006, 0.006, 0.0015, 0.0015],
        },
        # V1 decoupling policy: assume palm axis parallel to +Y during initial stabilization.
        "v1_palm_parallel_y": True,
    }


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


@dataclass
class HipArcData:
    """Offline-computed pedal-anchored hip posture arc on the bench surface."""
    s: np.ndarray          # (N,) arc length parameter in m (s=0 at neutral x=0)
    xy: np.ndarray         # (N, 2) world (dx, dy) hip displacement relative to neutral
    knee_L_deg: np.ndarray # (N,) left knee angle along arc
    knee_R_deg: np.ndarray # (N,) right knee angle along arc
    s_min: float
    s_max: float
    neutral_index: int


@dataclass
class CorridorResult:
    """Output of the online high-dimensional corridor solver."""
    times: np.ndarray              # (T,) seconds
    q: np.ndarray                  # (T, 8) smoothed corridor trajectory
    hip_offset: np.ndarray         # (T, 3) world hip slide offset (dx, dy, 0)
    q_checkpoints: np.ndarray      # (M, 8) sparse comfort checkpoints
    checkpoint_idx: np.ndarray     # (M,) frame indices of sparse checkpoints
    ellipsoid_det: np.ndarray      # (T,) determinant metric of local corridor slice
    margin_mm: np.ndarray          # (T,) minimum signed margin (mm, >=0 strictly inside hard bounds)
    diagnostics: dict[str, Any] = field(default_factory=dict)
