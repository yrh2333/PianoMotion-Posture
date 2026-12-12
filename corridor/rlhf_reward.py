"""Lightweight pluggable RLHF naturalness reward model R_theta(q; w).

Uses pure PyTorch/NumPy on ~14D scalar features:
  phi(q, w) = [q (8D), w_L_rel (3D), w_R_rel (3D)] -> scalar naturalness score R_theta.

When no human 3D labels exist yet, cleanly falls back to a smooth quadratic comfort
potential (zero blocking for v1 pipeline development). Once 3D Blender review labels
are saved to ``cache/rlhf_labels.jsonl``, trains in < 1 second on CPU/GPU via
Bradley-Terry pairwise loss + absolute negative-sample margin penalty.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class NaturalnessReward:
    """Pluggable naturalness potential: strong soft guide inside the hard legal corridor."""

    def __init__(self, synergy: dict[str, Any], weights_path: Path | None = None) -> None:
        sw = synergy["smoother_weights"]
        self.rest = np.asarray(sw["rest_state"], dtype=np.float64)
        self.comfort_w = np.asarray(sw["comfort"], dtype=np.float64)
        self.mlp_params: dict[str, np.ndarray] | None = None
        if weights_path is not None and weights_path.is_file():
            with np.load(weights_path) as z:
                self.mlp_params = {k: z[k].astype(np.float64) for k in z.files}

    @property
    def has_trained_rlhf(self) -> bool:
        return self.mlp_params is not None

    def _features(self, q: np.ndarray, wL_rel: np.ndarray, wR_rel: np.ndarray) -> np.ndarray:
        q_scale = np.array([0.15, 30.0, 20.0, 20.0, 20.0, 20.0, 45.0, 45.0], dtype=np.float64)
        qn = (q - self.rest) / q_scale
        return np.concatenate([qn, wL_rel / 0.4, wR_rel / 0.4], axis=-1)

    def score(self, q: np.ndarray, wL_rel: np.ndarray, wR_rel: np.ndarray) -> np.ndarray:
        """Higher score = more natural posture. Accepts (8,) or (N, 8)."""
        q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
        base = -0.5 * np.sum(self.comfort_w[None, :] * (q_arr - self.rest[None, :]) ** 2, axis=1)
        if self.mlp_params is None:
            return base[0] if np.ndim(q) == 1 else base
        wL = np.atleast_2d(np.asarray(wL_rel, dtype=np.float64))
        wR = np.atleast_2d(np.asarray(wR_rel, dtype=np.float64))
        x = self._features(q_arr, wL, wR)
        p = self.mlp_params
        h1 = x @ p["W1"].T + p["b1"]
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))  # SiLU
        h1 = (x @ p["W1"].T + p["b1"]) * (1.0 / (1.0 + np.exp(-np.clip(x @ p["W1"].T + p["b1"], -30.0, 30.0))))
        h2_lin = h1 @ p["W2"].T + p["b2"]
        h2 = h2_lin * (1.0 / (1.0 + np.exp(-np.clip(h2_lin, -30.0, 30.0))))
        rlhf = (h2 @ p["W3"].T + p["b3"]).ravel()
        total = base + 0.5 * rlhf
        return total[0] if np.ndim(q) == 1 else total


def train_rlhf_model(
    labels_jsonl: Path,
    synergy: dict[str, Any],
    out_weights: Path,
    epochs: int = 400,
    lr: float = 3e-3,
) -> dict[str, Any]:
    """Train lightweight 2-layer SiLU reward MLP from Blender 3D A/B review labels."""
    import torch
    import torch.nn as nn

    rows = [json.loads(line) for line in labels_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"标注文件为空：{labels_jsonl}")

    reward = NaturalnessReward(synergy)
    pairs_pos, pairs_neg, bad_feats = [], [], []
    for r in rows:
        wL = np.asarray(r["wL_rel"], dtype=np.float64)
        wR = np.asarray(r["wR_rel"], dtype=np.float64)
        fA = reward._features(np.asarray(r["qA"], dtype=np.float64), wL, wR)
        fB = reward._features(np.asarray(r["qB"], dtype=np.float64), wL, wR)
        choice = r["choice"]
        if choice == "A":
            pairs_pos.append(fA)
            pairs_neg.append(fB)
        elif choice == "B":
            pairs_pos.append(fB)
            pairs_neg.append(fA)
        elif choice == "both_bad":
            bad_feats.extend([fA, fB])

    torch.manual_seed(42)
    net = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)

    t_pos = torch.tensor(np.asarray(pairs_pos), dtype=torch.float32) if pairs_pos else None
    t_neg = torch.tensor(np.asarray(pairs_neg), dtype=torch.float32) if pairs_neg else None
    t_bad = torch.tensor(np.asarray(bad_feats), dtype=torch.float32) if bad_feats else None

    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.tensor(0.0)
        if t_pos is not None:
            diff = net(t_pos) - net(t_neg)
            loss = loss + torch.nn.functional.softplus(-diff).mean()
        if t_bad is not None:
            loss = loss + 0.5 * torch.relu(net(t_bad) + 1.0).pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        acc = float(((net(t_pos) > net(t_neg)).float().mean().item())) if t_pos is not None else 0.0

    params = {
        "W1": net[0].weight.detach().cpu().numpy(),
        "b1": net[0].bias.detach().cpu().numpy(),
        "W2": net[2].weight.detach().cpu().numpy(),
        "b2": net[2].bias.detach().cpu().numpy(),
        "W3": net[4].weight.detach().cpu().numpy(),
        "b3": net[4].bias.detach().cpu().numpy(),
    }
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_weights, **params)
    return {"pairs": len(pairs_pos), "bad_samples": len(bad_feats), "train_pair_acc": round(acc, 4), "loss": round(float(loss.item()), 4)}
