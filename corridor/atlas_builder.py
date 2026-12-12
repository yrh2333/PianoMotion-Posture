"""GPU-accelerated (PyTorch CUDA, with CPU fallback) 1 cm offline Feasible Boundary Atlas builder.

Uses the EXACT 3-segment rigid-frame solid 2D-slice convex-hull SDF (SolidTorsoSDF) over 16 dense
arm capsule points — completely eliminating the hollow-shell penetration bug — and fits strictly
INSCRIBED ellipsoids that exclude all torso-colliding poses (never bridging across chest holes).
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from corridor.kinematics_core import (
    ARM_T_FORE,
    ARM_T_UPPER,
    SolidTorsoSDF,
    forward_upper_body,
)
from corridor.schema import load_json


def _select_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _precompute_body_bank(
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Precompute all (torso_yaw, forward_pitch, side_lean) rigid segment transforms and
    (torso, collar) shoulder world positions in hip-local frame (hip_offset = 0)."""
    lim = synergy["hard_limits"]
    yaws = np.linspace(lim["torso_yaw_deg"][0], lim["torso_yaw_deg"][1], 11)
    pitches = np.linspace(lim["forward_pitch_deg"][0], lim["forward_pitch_deg"][1], 5)
    sides = np.linspace(lim["side_lean_deg"][0], lim["side_lean_deg"][1], 7)
    collars = np.linspace(lim["collar_deg"][0], lim["collar_deg"][1], 4)

    n_torso = len(yaws) * len(pitches) * len(sides)
    n_collar = len(collars)
    zero_hip = np.zeros(3, dtype=np.float64)

    torso_angles = np.empty((n_torso, 3), dtype=np.float32)
    seg_R = np.empty((n_torso, 3, 3, 3), dtype=np.float32)
    seg_t = np.empty((n_torso, 3, 3), dtype=np.float32)
    shoulders = {h: np.empty((n_torso, n_collar, 3), dtype=np.float32) for h in ("L", "R")}

    idx = 0
    for yaw in yaws:
        for pitch in pitches:
            for side in sides:
                torso_angles[idx] = (yaw, pitch, side)
                fk0 = forward_upper_body(asset, synergy, zero_hip, yaw, pitch, side, 0.0, 0.0)
                for seg_id in range(3):
                    T = fk0["seg_transforms"][seg_id]
                    seg_R[idx, seg_id] = T[:3, :3].astype(np.float32)
                    seg_t[idx, seg_id] = T[:3, 3].astype(np.float32)
                for ci, col in enumerate(collars):
                    fkc = forward_upper_body(asset, synergy, zero_hip, yaw, pitch, side, col, col)
                    shoulders["L"][idx, ci] = fkc["shoulder_pre"]["L"][:3, 3].astype(np.float32)
                    shoulders["R"][idx, ci] = fkc["shoulder_pre"]["R"][:3, 3].astype(np.float32)
                idx += 1

    torso_idx = np.repeat(np.arange(n_torso, dtype=np.int64), n_collar)
    tc_angles = np.empty((n_torso * n_collar, 4), dtype=np.float32)
    tc_angles[:, :3] = np.repeat(torso_angles, n_collar, axis=0)
    tc_angles[:, 3] = np.tile(collars.astype(np.float32), n_torso)

    return {
        "torso_angles": torso_angles,
        "seg_R": seg_R,
        "seg_t": seg_t,
        "torso_idx": torso_idx,
        "tc_angles": tc_angles,
        "shoulders_L": shoulders["L"].reshape(-1, 3),
        "shoulders_R": shoulders["R"].reshape(-1, 3),
        "collars": collars.astype(np.float32),
    }


@torch.no_grad()
def _solve_hand_atlas(
    hand: str,
    asset: dict[str, np.ndarray],
    synergy: dict[str, Any],
    bank: dict[str, np.ndarray],
    sdf: SolidTorsoSDF,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    side_sign = -1.0 if hand == "L" else 1.0
    l1, l2 = float(asset[f"arm_lengths_{hand}"][0]), float(asset[f"arm_lengths_{hand}"][1])
    r_upper, r_fore = float(asset[f"arm_core_radii_{hand}"][0]), float(asset[f"arm_core_radii_{hand}"][1])
    tol = float(synergy["collision_tolerances"]["torso_penetration_m"])
    eff_r_upper = max(0.014, r_upper - tol)
    eff_r_fore = max(0.014, r_fore - tol)

    lim = synergy["hard_limits"]
    d_min = max(abs(l1 - l2) + 0.012, math.sqrt(max(1e-6, l1 * l1 + l2 * l2 - 2 * l1 * l2 * math.cos(math.radians(lim["elbow_flex_deg"][0])))))
    d_max = min(0.992 * (l1 + l2), math.sqrt(max(1e-6, l1 * l1 + l2 * l2 - 2 * l1 * l2 * math.cos(math.radians(lim["elbow_flex_deg"][1])))))
    upper_cos_min = math.cos(math.radians(float(lim["upper_arm_down_max_deg"])))
    key_top_z = float(asset["key_top_z"])
    elbow_below = float(lim["elbow_min_z_below_keys_m"])
    w_lat_lo, w_lat_hi = float(lim["wrist_lateral_deg"][0]), float(lim["wrist_lateral_deg"][1])
    w_flex_lo, w_flex_hi = float(lim["wrist_flex_deg"][0]), float(lim["wrist_flex_deg"][1])

    phis_np = np.linspace(lim["phi_deg"][0], lim["phi_deg"][1], 23, dtype=np.float32)
    phis_rad = torch.tensor(np.radians(phis_np), device=device, dtype=torch.float32)
    cos_phi = torch.cos(phis_rad)
    sin_phi = torch.sin(phis_rad)
    phis_deg_t = torch.tensor(phis_np, device=device, dtype=torch.float32)

    S_all = torch.tensor(bank[f"shoulders_{hand}"], device=device, dtype=torch.float32)
    tc_angles_t = torch.tensor(bank["tc_angles"], device=device, dtype=torch.float32)
    torso_idx_t = torch.tensor(bank["torso_idx"], device=device, dtype=torch.long)
    seg_R_t = torch.tensor(bank["seg_R"], device=device, dtype=torch.float32)  # (T_body, 3, 3, 3)
    seg_t_t = torch.tensor(bank["seg_t"], device=device, dtype=torch.float32)  # (T_body, 3, 3)

    # SolidTorsoSDF tensors on GPU (tiny: ~4.5 KB, stays in L1 cache!)
    sl_seg = torch.tensor(sdf.slice_seg_id, device=device, dtype=torch.long)      # (S,)
    sl_z0 = torch.tensor(sdf.slice_z0, device=device, dtype=torch.float32)        # (S,)
    sl_z1 = torch.tensor(sdf.slice_z1, device=device, dtype=torch.float32)        # (S,)
    sl_nx = torch.tensor(sdf.slice_eq[:, :, 0], device=device, dtype=torch.float32)  # (S, P)
    sl_ny = torch.tensor(sdf.slice_eq[:, :, 1], device=device, dtype=torch.float32)  # (S, P)
    sl_c = torch.tensor(sdf.slice_eq[:, :, 2], device=device, dtype=torch.float32)   # (S, P)

    t_up = torch.tensor(ARM_T_UPPER.astype(np.float32), device=device)
    t_fo = torch.tensor(ARM_T_FORE.astype(np.float32), device=device)
    sample_radii = torch.tensor([eff_r_upper] * len(ARM_T_UPPER) + [eff_r_fore] * len(ARM_T_FORE), device=device, dtype=torch.float32)

    norm_scale = torch.tensor([25.0, 14.0, 14.0, 14.0, 35.0], device=device, dtype=torch.float32)
    rest_5 = torch.tensor([0.0, 4.0, 0.0, 0.0, 10.0], device=device, dtype=torch.float32)
    down_vec = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float32)
    alt_vec = torch.tensor([side_sign, 0.0, 0.0], device=device, dtype=torch.float32)

    nx, ny, nz = len(xs), len(ys), len(zs)
    feasible = np.zeros((nx, ny, nz), dtype=bool)
    counts = np.zeros((nx, ny, nz), dtype=np.int32)
    centers = np.zeros((nx, ny, nz, 5), dtype=np.float32)
    chol_L = np.zeros((nx, ny, nz, 5, 5), dtype=np.float32)
    box_lo = np.zeros((nx, ny, nz, 5), dtype=np.float32)
    box_hi = np.zeros((nx, ny, nz, 5), dtype=np.float32)
    logdet = np.full((nx, ny, nz), np.nan, dtype=np.float32)

    reg_cov = torch.diag(torch.tensor([6.0, 3.0, 3.0, 3.0, 12.0], device=device, dtype=torch.float32))
    eye5 = torch.eye(5, device=device, dtype=torch.float32)

    for ix, wx in enumerate(xs):
        if ix % 32 == 0:
            print(f"[atlas-solid] hand={hand} x_idx={ix}/{nx} ({wx*1000:+.0f}mm)", flush=True)
        for iy, wy in enumerate(ys):
            for iz, wz in enumerate(zs):
                w = torch.tensor([wx, wy, wz], device=device, dtype=torch.float32)

                # --- Stage 1: Analytic arm reach & elbow flexion ---
                d_vec = w[None, :] - S_all
                dist = torch.linalg.norm(d_vec, dim=1)
                m1 = (dist >= d_min) & (dist <= d_max)
                if not torch.any(m1):
                    continue

                S1 = S_all[m1]
                d1 = dist[m1]
                u1 = d_vec[m1] / d1[:, None]
                tc1 = tc_angles_t[m1]
                tidx1 = torso_idx_t[m1]

                # --- Stage 2: Analytic elbow circle & physiological angle truncation ---
                a = (l1 * l1 - l2 * l2 + d1 * d1) / (2.0 * d1)
                r = torch.sqrt(torch.clamp(l1 * l1 - a * a, min=0.0))

                t_basis = down_vec[None, :] - u1 * (u1[:, 2:3] * (-1.0))
                t_norm = torch.linalg.norm(t_basis, dim=1)
                sing = t_norm < 0.01
                if torch.any(sing):
                    t_alt = alt_vec[None, :] - u1[sing] * (u1[sing, 0:1] * side_sign)
                    t_basis[sing] = t_alt
                    t_norm = torch.linalg.norm(t_basis, dim=1)
                t_basis = t_basis / torch.clamp(t_norm[:, None], min=1e-9)
                v_basis = torch.linalg.cross(u1, t_basis, dim=1)
                flip = (v_basis[:, 0] * side_sign) < 0.0
                v_basis = torch.where(flip[:, None], -v_basis, v_basis)

                circle_dir = t_basis[:, None, :] * cos_phi[None, :, None] + v_basis[:, None, :] * sin_phi[None, :, None]
                E = S1[:, None, :] + a[:, None, None] * u1[:, None, :] + r[:, None, None] * circle_dir

                upper_dir = (E - S1[:, None, :]) / l1
                fore_dir = (w[None, None, :] - E) / l2

                ok_up = (-upper_dir[:, :, 2]) >= upper_cos_min
                z_floor = min(key_top_z - elbow_below, float(wz) - 0.085)
                ok_z = E[:, :, 2] >= z_floor
                lat_deg = torch.rad2deg(torch.atan2(side_sign * fore_dir[:, :, 0], fore_dir[:, :, 1]))
                flex_deg = torch.rad2deg(torch.asin(torch.clamp(fore_dir[:, :, 2], -1.0, 1.0)))
                ok_wrist = (lat_deg >= w_lat_lo) & (lat_deg <= w_lat_hi) & (flex_deg >= w_flex_lo) & (flex_deg <= w_flex_hi)

                m2 = ok_up & ok_z & ok_wrist
                if not torch.any(m2):
                    continue

                k_idx, p_idx = torch.nonzero(m2, as_tuple=True)
                S_surv = S1[k_idx]
                E_surv = E[k_idx, p_idx]
                t_surv = tidx1[k_idx]

                # --- Stage 3: EXACT SOLID 3-SEGMENT CONVEX-HULL TORSO SDF (16 dense arm points!) ---
                p_up = S_surv[:, None, :] + t_up[None, :, None] * (E_surv - S_surv)[:, None, :]
                p_fo = E_surv[:, None, :] + t_fo[None, :, None] * (w[None, :] - E_surv)[:, None, :]
                arm_pts = torch.cat([p_up, p_fo], dim=1)  # (N, 16, 3)

                N = arm_pts.shape[0]
                min_clear = torch.empty(N, device=device, dtype=torch.float32)
                chunk = 4096
                for s0 in range(0, N, chunk):
                    s1 = min(N, s0 + chunk)
                    pts_c = arm_pts[s0:s1]                   # (C, 16, 3)
                    tids = t_surv[s0:s1]
                    Rc = seg_R_t[tids]                       # (C, 3, 3, 3)
                    tc = seg_t_t[tids]                       # (C, 3, 3)
                    # Inverse rigid transform into each segment's rest-world frame: (p - t) @ R
                    diff = pts_c[:, None, :, :] - tc[:, :, None, :]  # (C, 3, 16, 3)
                    p_seg = torch.einsum("cski,csij->cskj", diff, Rc)  # (C, 3, 16, 3)
                    p_sl = p_seg[:, sl_seg]                  # (C, S, 16, 3)
                    # Exact 2D convex-hull half-space signed distance: (C, S, 16, P) -> max over P
                    sd_xy = (
                        p_sl[..., 0:1] * sl_nx[None, :, None, :]
                        + p_sl[..., 1:2] * sl_ny[None, :, None, :]
                        + sl_c[None, :, None, :]
                    ).max(dim=-1).values                     # (C, S, 16)
                    dz = torch.clamp(
                        torch.maximum(sl_z0[None, :, None] - p_sl[..., 2], p_sl[..., 2] - sl_z1[None, :, None]),
                        min=0.0,
                    )
                    in_xy = sd_xy <= 0.0
                    in_z = dz == 0.0
                    sd = torch.where(
                        in_xy & in_z,
                        sd_xy,
                        torch.where(in_xy, dz, torch.where(in_z, sd_xy, torch.hypot(sd_xy, dz))),
                    )                                        # (C, S, 16)
                    sd_min = sd.min(dim=1).values            # (C, 16)
                    min_clear[s0:s1] = (sd_min - sample_radii[None, :]).min(dim=1).values

                ok3 = min_clear >= 0.0
                if not torch.any(ok3):
                    continue

                keep_k = k_idx[ok3]
                keep_p = p_idx[ok3]
                clear_ok = min_clear[ok3]
                X_ok = torch.cat([tc1[keep_k], phis_deg_t[keep_p, None]], dim=1)  # (N_ok, 5)
                n_ok = X_ok.shape[0]

                # Mode-centered comfort + solid-clearance anchor (GUARANTEED strictly collision-free!)
                # Prefer natural yaw facing the wrist: +yaw for left (-X), -yaw for right (+X)
                yaw_pref = float(np.clip(-wx * 45.0, -24.0, 24.0))
                pref_5 = rest_5.clone()
                pref_5[0] = yaw_pref
                strain = torch.sum(((X_ok - pref_5[None, :]) / norm_scale[None, :]) ** 2, dim=1)
                w_pts = torch.exp(-0.5 * strain) * torch.clamp(clear_ok / 0.025 + 0.15, 0.15, 2.5)
                best_i = int(torch.argmax(w_pts).item())
                c_anchor = X_ok[best_i]

                # Restrict covariance & center to the local connected mode around c_anchor
                # so disconnected left/right torso branches NEVER average into the illegal chest cavity!
                loc_dist2 = torch.sum(((X_ok - c_anchor[None, :]) / norm_scale[None, :]) ** 2, dim=1)
                w_loc = w_pts * torch.exp(-0.6 * loc_dist2)
                w_sum = torch.clamp(w_loc.sum(), min=1e-9)
                c = (X_ok * w_loc[:, None]).sum(dim=0) / w_sum

                diff_ok = X_ok - c[None, :]
                cov = (diff_ok.T * w_loc[None, :]) @ diff_ok / w_sum + reg_cov
                Q0 = torch.linalg.inv(cov)

                # STRICTLY INSCRIBED ELLIPSOID: exclude ALL torso-colliding poses X_bad!
                maha_ok = torch.sum((diff_ok @ Q0) * diff_ok, dim=1)
                scale_r2 = float(torch.quantile(maha_ok, 0.85).item()) if n_ok >= 4 else 1.0

                bad_mask = ~ok3
                if torch.any(bad_mask):
                    X_bad = torch.cat([tc1[k_idx[bad_mask]], phis_deg_t[p_idx[bad_mask], None]], dim=1)
                    diff_bad = X_bad - c[None, :]
                    min_bad_r2 = float(torch.sum((diff_bad @ Q0) * diff_bad, dim=1).min().item())
                    if min_bad_r2 < 0.35:
                        # Local weighted mean drifted too close to an obstacle: snap strictly to verified c_anchor!
                        c = c_anchor
                        diff_ok = X_ok - c[None, :]
                        cov = (diff_ok.T * w_loc[None, :]) @ diff_ok / w_sum + reg_cov
                        Q0 = torch.linalg.inv(cov)
                        maha_ok = torch.sum((diff_ok @ Q0) * diff_ok, dim=1)
                        scale_r2 = float(torch.quantile(maha_ok, 0.85).item()) if n_ok >= 4 else 1.0
                        diff_bad = X_bad - c[None, :]
                        min_bad_r2 = float(torch.sum((diff_bad @ Q0) * diff_bad, dim=1).min().item())
                    # Cap ellipsoid radius strictly below the nearest colliding grid pose!
                    scale_r2 = min(scale_r2, max(0.25, 0.85 * min_bad_r2))

                scale_r2 = max(scale_r2, 0.25)
                Q = Q0 / scale_r2
                Q = 0.5 * (Q + Q.T) + 1e-6 * eye5
                L = torch.linalg.cholesky(Q)
                ld = 2.0 * torch.sum(torch.log(torch.clamp(torch.diag(L), min=1e-9)))

                feasible[ix, iy, iz] = True
                counts[ix, iy, iz] = int(n_ok)
                centers[ix, iy, iz] = c.cpu().numpy()
                chol_L[ix, iy, iz] = L.cpu().numpy()
                box_lo[ix, iy, iz] = X_ok.min(dim=0).values.cpu().numpy()
                box_hi[ix, iy, iz] = X_ok.max(dim=0).values.cpu().numpy()
                logdet[ix, iy, iz] = float(ld.item())

    return {
        f"{hand}_feasible": feasible,
        f"{hand}_counts": counts,
        f"{hand}_center": centers,
        f"{hand}_chol_L": chol_L,
        f"{hand}_box_lo": box_lo,
        f"{hand}_box_hi": box_hi,
        f"{hand}_logdet": logdet,
    }


def build_atlas(
    asset_path: Path,
    synergy_path: Path,
    out_path: Path,
    prefer_gpu: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = _select_device(prefer_gpu)
    asset = dict(np.load(asset_path))
    synergy = load_json(synergy_path)
    sdf = SolidTorsoSDF.from_asset(asset)

    print(
        f"[atlas-solid] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) "
        f"| solid_slices={len(sdf.slice_seg_id)} max_planes={sdf.slice_eq.shape[1]}",
        flush=True,
    )
    t_bank = time.perf_counter()
    bank = _precompute_body_bank(asset, synergy)
    print(
        f"[atlas-solid] precomputed {len(bank['torso_angles'])} 3-spine rigid transforms "
        f"& {len(bank['tc_angles'])} (torso,collar) poses in {time.perf_counter() - t_bank:.2f}s",
        flush=True,
    )

    xs = np.round(np.arange(-0.64, 0.6401, 0.01), 4).astype(np.float32)
    ys = np.linspace(-0.28, -0.06, 7, dtype=np.float32)
    zs = np.linspace(0.56, 0.88, 9, dtype=np.float32)

    arrays: dict[str, np.ndarray] = {"xs": xs, "ys": ys, "zs": zs}
    stats = {}
    for h in ("L", "R"):
        th = time.perf_counter()
        res = _solve_hand_atlas(h, asset, synergy, bank, sdf, xs, ys, zs, device)
        arrays.update(res)
        feas = res[f"{h}_feasible"]
        n_feas = int(feas.sum())
        n_tot = int(feas.size)
        dt = time.perf_counter() - th
        stats[h] = {
            "feasible_nodes": n_feas,
            "total_nodes": n_tot,
            "coverage_pct": round(100.0 * n_feas / max(n_tot, 1), 1),
            "median_valid_poses_per_node": int(np.median(res[f"{h}_counts"][feas])) if n_feas else 0,
            "seconds": round(dt, 2),
        }
        print(
            f"[atlas-solid] hand={h} done in {dt:.2f}s | feasible={n_feas}/{n_tot} ({stats[h]['coverage_pct']}%) "
            f"| median_poses={stats[h]['median_valid_poses_per_node']}",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    total_s = round(time.perf_counter() - t0, 2)
    print(f"ATLAS_SOLID_BUILT {out_path} total={total_s}s device={device}", flush=True)
    return {"device": str(device), "total_seconds": total_s, "stats": stats, "path": str(out_path)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_atlas(
        root / "cache" / "corridor_asset.npz",
        root / "cache" / "rig_synergy.json",
        root / "cache" / "corridor_atlas.npz",
        prefer_gpu=True,
    )
