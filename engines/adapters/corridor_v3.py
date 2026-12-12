"""Decoupled engine adapter for High-Dimensional Feasible Corridor solver (corridor-v3).

Plugs directly into ``engines/registry.json`` — zero GUI modifications required!
Uses upstream v2 strictly as an unmodified wrist-trajectory producer, then runs:
  1. Auto-verify/build offline character assets (corridor_asset.npz, hip_arc.npz, corridor_atlas.npz);
  2. Online high-dimensional corridor smoothing (corridor/tube_solver.py) strictly from (L_wrist, R_wrist);
  3. Bake updated motion.npz + per-frame leg FK + native Blender verification (corridor/blender_writer.py);
  4. Optional Yamaha C5 SFZ revoicing + official blend_audit.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from corridor.atlas_builder import build_atlas
from corridor.blender_writer import bake_motion_arrays
from corridor.hip_arc import build_hip_arc, load_hip_arc, save_hip_arc
from corridor.rlhf_reward import NaturalnessReward
from corridor.schema import load_json
from corridor.tube_solver import AtlasLookup, solve_corridor_trajectory
from engines.adapters.upstream_v2 import _build_env, _prepare_inputs, _stream_process
from engines.audio_revoice import render_yamaha_wav, replace_blend_audio
from engines.protocol import emit_event, resolve_path


def _ensure_offline_assets(root: Path, blender_exe: Path, blend_src: Path, env: dict[str, str]) -> tuple[Path, Path, Path, Path]:
    cache = root / "cache"
    asset_p = cache / "corridor_asset.npz"
    syn_p = cache / "rig_synergy.json"
    arc_p = cache / "hip_arc.npz"
    atlas_p = cache / "corridor_atlas.npz"

    if not asset_p.is_file() or not syn_p.is_file():
        emit_event("导出角色资产包", "首次运行：提取三节腰胸形变网格、腿脚踏板与协同矩阵 B", 6)
        res = subprocess.run(
            [str(blender_exe), "-b", str(blend_src), "--python-exit-code", "1",
             "--python", str(root / "corridor" / "asset_export.py"), "--", "--out-dir", str(cache)],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"导出 corridor 资产失败：\n{res.stdout}\n{res.stderr}")

    if not arc_p.is_file():
        emit_event("计算臀部姿态弧线", "根据脚踩踏板与自然大小腿角度导出合法臀部弧线", 8)
        arc = build_hip_arc(dict(np.load(asset_p)), load_json(syn_p))
        save_hip_arc(arc_p, arc)

    if not atlas_p.is_file():
        emit_event("构建 1 cm 合法边界库", "首次运行：GPU 批量扫描 1 cm 腕位合法边界矩阵（后续自动复用）", 10)
        build_atlas(asset_p, syn_p, atlas_p, prefer_gpu=True)

    return asset_p, syn_p, arc_p, atlas_p


def run_from_existing_wrists(
    source_run_dir: Path,
    out_dir: Path,
    root: Path,
    soundfont: dict[str, Any] | None = None,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Fast A/B mode: reuse wrist trajectories (motion.npz & plan.json) from an existing run,
    re-solve entire body + hip arc + shoulders + arms via corridor-v3, and write performer.blend."""
    from engines.protocol import load_registry

    t0 = time.perf_counter()
    reg = load_registry(root)
    scene = next((s for s in reg["scenes"] if s["id"] == reg["default_scene"]), reg["scenes"][0])
    sf = soundfont or next((s for s in reg["soundfonts"] if s["id"] == reg["default_soundfont"]), reg["soundfonts"][0])

    fake_req = {"registry": reg, "scene": scene, "soundfont": sf}
    env = _build_env(fake_req, root)
    os.environ["PIANOMOTION_HAND_CALIBRATION"] = env["PIANOMOTION_HAND_CALIBRATION"]
    os.environ["PIANOMOTION_RIG"] = env["PIANOMOTION_RIG"]
    blender_exe = resolve_path(root, reg["blender_exe"], "BLENDER_EXE")
    blend_src = resolve_path(root, scene["blend"])
    rig_path = resolve_path(root, scene["rig"])

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy wrist/plan/audio/inputs files from source run
    for fname in ("plan.json", "report.json", "preview.wav"):
        src_f = source_run_dir / fname
        if src_f.is_file():
            shutil.copyfile(src_f, out_dir / fname)
    if (source_run_dir / "inputs").is_dir():
        shutil.copytree(source_run_dir / "inputs", out_dir / "inputs", dirs_exist_ok=True)

    asset_p, syn_p, arc_p, atlas_p = _ensure_offline_assets(root, blender_exe, blend_src, env)
    asset = dict(np.load(asset_p))
    synergy = load_json(syn_p)
    hip_arc = load_hip_arc(arc_p)
    atlas = AtlasLookup(atlas_p)
    rlhf_p = root / "cache" / "rlhf_reward.npz"
    reward = NaturalnessReward(synergy, rlhf_p if rlhf_p.is_file() else None)

    emit_event("高维管道平滑求解", "按双腕轨迹查 1 cm 边界库、拉直带速度/加速度上限的高维曲线", 45)
    base_motion = dict(np.load(source_run_dir / "motion.npz"))
    corridor_res = solve_corridor_trajectory(
        base_motion["times"], base_motion["L_wrist"], base_motion["R_wrist"],
        asset, synergy, hip_arc, atlas, reward=reward,
    )

    emit_event("生成全身骨骼与双腿 IK", "将高维曲线展开为三节腰胸、单肩、双臂与踏板联动双腿四元数", 65)
    new_motion, bake_stats = bake_motion_arrays(base_motion, corridor_res, rig_path, asset, synergy)
    np.savez_compressed(out_dir / "motion.npz", **new_motion)

    # Record corridor diagnostics in report.json before Blender write
    report_path = out_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    report["rig"] = rig_path.name
    report["corridor_v3"] = {**corridor_res.diagnostics, **bake_stats}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    emit_event("写入 Blender 动画", "写入全身骨骼、琴键、踏板与音轨并执行原生网格抽检", 78)
    w_res = subprocess.run(
        [str(blender_exe), "-b", str(blend_src), "--python-exit-code", "1",
         "--python", str(root / "corridor" / "blender_writer.py"), "--", "--run-dir", str(out_dir)],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if w_res.returncode != 0:
        raise RuntimeError(f"corridor Blender 写入失败：\n{w_res.stdout}\n{w_res.stderr}")
    print(w_res.stdout, flush=True)

    blend_out = out_dir / "performer.blend"
    wav_out = out_dir / "preview.wav"
    if sf["id"] == "yamaha" and (out_dir / "inputs" / "timeline.json").is_file():
        emit_event("切换雅马哈 C5 音色", "离线渲染本地雅马哈 C5 音轨...", 90)
        yamaha_wav = out_dir / "preview_yamaha.wav"
        render_yamaha_wav(out_dir, root, resolve_path(root, sf["dll"]), resolve_path(root, sf["file"]), yamaha_wav)
        shutil.copyfile(yamaha_wav, wav_out)
        replace_blend_audio(blender_exe, blend_out, wav_out, env)

    audit_ok = True
    if run_audit:
        emit_event("核验成品动画", "运行官方 blend_audit.py...", 96)
        audit_script = root / "upstream" / "pianist" / "checks" / "blend_audit.py"
        a_res = subprocess.run(
            [str(blender_exe), "-b", str(blend_out), "--python-exit-code", "1",
             "--python", str(audit_script), "--", str(out_dir)],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        audit_ok = a_res.returncode == 0
        if not audit_ok:
            raise RuntimeError(f"blend_audit 核验失败：\n{a_res.stdout}\n{a_res.stderr}")

    final_report = json.loads(report_path.read_text(encoding="utf-8"))
    listening = final_report.get("listening", {})
    native_check = final_report.get("blender", {}).get("native_check", {})
    elapsed = round(time.perf_counter() - t0, 1)
    emit_event("生成完成", f"高维管道算法完成（耗时 {elapsed} 秒）", 100)
    return {
        "ok": True,
        "api_version": 2,
        "algorithm": "corridor-v3",
        "algorithm_name": "高维可行管道算法（corridor-v3）",
        "scene": scene["id"],
        "soundfont": sf["id"],
        "blend_path": str(blend_out),
        "wav_path": str(wav_out),
        "report_path": str(report_path),
        "elapsed_seconds": elapsed,
        "summary": {
            "source_notes": listening.get("source_notes"),
            "played_notes": listening.get("played"),
            "omitted_notes": listening.get("omitted"),
            "omitted_ratio": listening.get("omitted_ratio"),
            "worst_pad_difference_mm": native_check.get("worst_pad_difference_mm"),
            "audit_ok": audit_ok,
            "corridor": final_report.get("corridor_v3", {}),
            "ankle_drift_mm": final_report.get("blender", {}).get("staging", {}).get("hip_slide_ankle_drift_mm"),
        },
    }


def run_job(req: dict[str, Any], root: Path) -> dict[str, Any]:
    """Full MIDI-to-Blender job invoked by engines/run.py (and 琴奏工坊 GUI)."""
    t0 = time.perf_counter()
    out_dir: Path = req["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "task.log"

    reg = req["registry"]
    scene = req["scene"]
    blender_exe = resolve_path(root, reg["blender_exe"], "BLENDER_EXE")
    blend_src = resolve_path(root, scene["blend"])
    env = _build_env(req, root)

    # 1. Ensure offline character corridor atlas exists
    _ensure_offline_assets(root, blender_exe, blend_src, env)

    # 2. Produce decoupled wrist trajectories + finger curves via unmodified upstream pipeline.
    #    Fast corridor-only branch: point upstream at a trunk-less rig link + PIANOMOTION_REAIM=0
    #    so upstream SKIPS its redundant elbows + reaim + attitude stages (saving ~10 min per song!)
    #    while keeping fingering, wrist paths, finger keyposes, keys, damper & eyes 100% intact!
    emit_event("读取 MIDI 与生成双腕轨迹", f"解析 {req['midi'].name}（分流提速：跳过上游冗余肘部/重瞄阶段）", 15)
    inputs_dir, _ = _prepare_inputs(req, root)
    stage_dir = out_dir / "_upstream_wrists"
    stage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(inputs_dir, stage_dir / "inputs", dirs_exist_ok=True)

    rig_orig = resolve_path(root, scene["rig"])
    rig_notrunk = rig_orig.with_name(f"{rig_orig.stem}_notrunk.json")
    if (not rig_notrunk.is_file()) or rig_notrunk.stat().st_size != rig_orig.stat().st_size:
        shutil.copyfile(rig_orig, rig_notrunk)

    solver_py = resolve_path(root, reg["solver_python"], "PIANOMOTION_PYTHON")
    cmd = [
        str(solver_py), "-m", "performer.pipeline",
        "--inputs", str(inputs_dir),
        "--output", str(stage_dir),
    ]
    if req.get("workers"):
        cmd += ["--workers", str(req["workers"])]
    if req.get("end_seconds") is not None:
        cmd += ["--end", str(req["end_seconds"])]

    env_pipe = dict(
        env,
        PYTHONPATH=str(root / "upstream" / "pianist"),
        PIANOMOTION_RIG=str(rig_notrunk),
        PIANOMOTION_REAIM="0",
    )
    rc = _stream_process(cmd, env_pipe, log_file)
    if rc != 0:
        raise RuntimeError(f"上游指法与双腕轨迹生成失败（退出码 {rc}），详见 {log_file}")

    # 3. Solve full upper body + hip arc + legs via our corridor solver & write Blender
    res = run_from_existing_wrists(
        source_run_dir=stage_dir,
        out_dir=out_dir,
        root=root,
        soundfont=req["soundfont"],
        run_audit=req.get("run_audit", True),
    )
    res["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    res["log_path"] = str(log_file)
    return res
