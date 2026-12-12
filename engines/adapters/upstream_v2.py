"""Adapter for upstream document97/midi-to-PianoMotion 2nd-gen (fp32-numba).

Upstream files under ``upstream/`` are never modified.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

from engines.audio_revoice import render_yamaha_wav, replace_blend_audio
from engines.protocol import emit_event, resolve_path


def _build_env(req: dict[str, Any], root: Path) -> dict[str, str]:
    reg = req["registry"]
    scene = req["scene"]
    # Always point FluidSynth at the default Fazioli SF2 for upstream's built-in audio render.
    fazioli = next((s for s in reg["soundfonts"] if s["id"] == "fazioli"), reg["soundfonts"][0])

    env = os.environ.copy()
    if reg.get("blender_user_resources"):
        env["BLENDER_USER_RESOURCES"] = str(resolve_path(root, reg["blender_user_resources"], "BLENDER_USER_RESOURCES"))
    env.update({
        "PIANOMOTION_PYTHON": str(resolve_path(root, reg["solver_python"], "PIANOMOTION_PYTHON")),
        "PIANOMOTION_RIG": str(resolve_path(root, scene["rig"])),
        "PIANOMOTION_HAND_CALIBRATION": str(resolve_path(root, scene["calibration"])),
        "PIANOMOTION_ENVELOPES": str(resolve_path(root, scene["envelopes"])),
        "PIANOMOTION_CHARACTER_SCALE": str(scene["character_scale"]),
        "PIANOMOTION_HAND_SCALE": str(scene["hand_scale"]),
        "PIANOMOTION_BENCH_LEGS": str(scene["bench_legs"]),
        "PIANOMOTION_FLUIDSYNTH": str(resolve_path(root, fazioli["fluidsynth"], "PIANOMOTION_FLUIDSYNTH")),
        "PIANOMOTION_SOUNDFONT": str(resolve_path(root, fazioli["file"], "PIANOMOTION_SOUNDFONT")),
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
    })
    for k in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_PLATFORM", "PYTHONHOME"):
        env.pop(k, None)
    return env


def _sanitize_unsupported_ccs(timeline: dict[str, Any]) -> list[str]:
    """Strip or translate harmless DAW MIDI reset CCs (121/120/123, zero-value 66) before upstream damper parsing.

    Upstream's damper.py marks an entire channel unresolved if CC 66/120/121/123 appears anywhere on that
    channel (even a standard MuseScore/FL Studio CC 121 Reset All Controllers at t=0.0s).
    """
    duration = float(timeline.get("duration") or 0.0)
    notes_out: list[str] = []
    cleaned = []
    dropped_counts: dict[int, int] = {}
    converted_121 = 0
    for ev in timeline.get("events", []):
        msg = ev.get("message") or {}
        if msg.get("type") == "control_change":
            cc = int(msg.get("control", -1))
            sec = float(ev.get("seconds", 0.0))
            val = int(msg.get("value", 0))
            if cc in (120, 121, 123):
                if cc == 121 and 0.05 < sec < max(0.05, duration - 0.10):
                    ev2 = dict(ev, message=dict(msg, control=64, value=0))
                    cleaned.append(ev2)
                    converted_121 += 1
                else:
                    dropped_counts[cc] = dropped_counts.get(cc, 0) + 1
                continue
            if cc == 66 and val < 64:
                dropped_counts[cc] = dropped_counts.get(cc, 0) + 1
                continue
        cleaned.append(ev)
    timeline["events"] = cleaned
    if dropped_counts:
        summary = ", ".join(f"CC{k}×{v}" for k, v in sorted(dropped_counts.items()))
        notes_out.append(f"已自动过滤无害 MIDI 复位控制消息（{summary}）")
    if converted_121:
        notes_out.append(f"已将曲中 {converted_121} 条 CC121 转换为踏板释放 CC64=0")
    return notes_out


def _prepare_inputs(req: dict[str, Any], root: Path) -> tuple[Path, dict[str, Any]]:
    """Build timeline.json and demands.json directly inside <output_dir>/inputs without touching upstream/."""
    pianist = root / "upstream" / "pianist"
    if str(pianist) not in sys.path:
        sys.path.insert(0, str(pianist))
    import mido
    from midi_input.damper import infer_pedal
    from midi_input.hold_demands import build_hold_demands
    from midi_input.timeline import load_midi

    out_inputs = req["output_dir"] / "inputs"
    src_dir = out_inputs / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    midi_copy = src_dir / req["midi"].name
    if req["midi"].resolve() != midi_copy.resolve():
        shutil.copyfile(req["midi"], midi_copy)

    hand_map: dict[str, str] = {}
    for hand, track in (("R", req.get("right_track")), ("L", req.get("left_track"))):
        if track is not None:
            chs = sorted({m.channel for m in mido.MidiFile(midi_copy).tracks[track] if m.type == "note_on"})
            hand_map.update({f"{track}:{c}": hand for c in chs})

    timeline = load_midi(midi_copy, hand_map)
    sanitize_notes = _sanitize_unsupported_ccs(timeline)
    for note_msg in sanitize_notes:
        print(f"[midi-sanitize] {note_msg}", flush=True)
    inferred = infer_pedal(timeline)
    demands = build_hold_demands(timeline)
    if int(demands.get("resolved_notes", 0)) <= 0:
        unsup = demands.get("unsupported_controls", [])
        raise ValueError(
            f"MIDI 解析后有效音符为 0（原始音符 {demands.get('input_notes', 0)}，"
            f"不支持的控制器：{unsup[:5]}）。请检查 MIDI 音轨或控制器事件。"
        )
    (out_inputs / "timeline.json").write_text(json.dumps(timeline, default=str), encoding="utf-8")
    (out_inputs / "demands.json").write_text(json.dumps(demands, default=str), encoding="utf-8")
    info = {
        "notes": len(timeline["notes"]),
        "resolved_notes": int(demands.get("resolved_notes", 0)),
        "duration": round(float(timeline["duration"]), 2),
        "inferred_pedal": bool(inferred),
    }
    return out_inputs, info


def _stream_process(cmd: list[str], env: dict[str, str], log_file: Path) -> int:
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    stage_rules = [
        (r"^pair table\s+(\d+)%", lambda m: ("读取手型配对表", f"配对表计算 {m.group(1)}%", 12 + int(m.group(1)) // 12)),
        (r"^\[pair awkwardness\]", lambda m: ("评估和弦手型", "预计算和弦别扭度", 22)),
        (r"^\[planning\] round 1", lambda m: ("安排双手指法", "第 1 轮束搜索指法规划", 28)),
        (r"^\[planning\] round 2", lambda m: ("安排双手指法", "第 2 轮指蹼/手型重规划", 38)),
        (r"^\[anchor poses\]", lambda m: ("解算按键姿态", "求解关键触键手姿", 46)),
        (r"^\[coherence 1/1\]\s+\d+/\d+\s+\(100%\)", lambda m: ("生成双腕路径", "姿态连贯完成，正在细化双腕轨迹与两轮触键检查（此段耗时较长且无细进度条，属正常运行）", 52)),
        (r"^\[wrist path", lambda m: ("生成手腕轨迹", "检查并细化双腕移动路径", 56)),
        (r"^\[elbows\]", lambda m: ("躯干避让与肘部求解", "计算无穿模肘部曲线与上身让位", 66)),
        (r"^\[reaim\]|^\[attitude\]", lambda m: ("手腕二次重瞄", "对齐手指方向与手腕舒适角", 72)),
        (r"^\[finger", lambda m: ("生成手指动作", "求解逐指击键与避让轨迹", 78)),
        (r"^\[frames\b", lambda m: ("解算逐帧动作", "生成 60fps 动作曲线", 84)),
        (r"^PERFORMER_SAVED", lambda m: ("写入 Blender 完成", "原生蒙皮抽检通过，已保存动画", 92)),
    ]
    assert proc.stdout is not None
    with log_file.open("a", encoding="utf-8") as lf:
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            lf.write(line + "\n")
            print(line, flush=True)
            for pattern, fn in stage_rules:
                match = re.search(pattern, line)
                if match:
                    stage, detail, pct = fn(match)
                    emit_event(stage, detail, pct)
                    break
    return proc.wait()


def run_job(req: dict[str, Any], root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir: Path = req["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "task.log"

    reg = req["registry"]
    scene = req["scene"]
    blender_exe = resolve_path(root, reg["blender_exe"], "BLENDER_EXE")
    blend_src = resolve_path(root, scene["blend"])
    rig_path = resolve_path(root, scene["rig"])
    if not blender_exe.is_file():
        raise FileNotFoundError(f"未找到便携 Blender：{blender_exe}")
    if not blend_src.is_file():
        raise FileNotFoundError(f"未找到场景资产：{blend_src}")
    if not rig_path.is_file():
        raise FileNotFoundError(f"未找到骨架缓存：{rig_path}（请先执行 rig_export）")

    emit_event("读取 MIDI", f"解析 {req['midi'].name}", 5)
    inputs_dir, midi_info = _prepare_inputs(req, root)
    emit_event("准备演奏场景", f"共 {midi_info['notes']} 音，时长 {midi_info['duration']} 秒", 10)

    env = _build_env(req, root)
    blender_main = root / "upstream" / "pianist" / "performer" / "blender_main.py"
    cmd = [
        str(blender_exe),
        "-b",
        str(blend_src),
        "--python-exit-code",
        "1",
        "--python",
        str(blender_main),
        "--",
        "--inputs",
        str(inputs_dir),
        "--output",
        str(out_dir),
    ]
    if req.get("workers"):
        cmd += ["--workers", str(req["workers"])]
    if req.get("end_seconds") is not None:
        cmd += ["--end", str(req["end_seconds"])]

    rc = _stream_process(cmd, env, log_file)
    if rc != 0:
        raise RuntimeError(f"上游第 2 代求解/写入失败（退出码 {rc}），详情见 {log_file}")

    blend_out = out_dir / "performer.blend"
    wav_out = out_dir / "preview.wav"
    report_path = out_dir / "report.json"

    sf = req["soundfont"]
    if sf["id"] == "yamaha":
        emit_event("切换雅马哈 C5 音源", "正在使用本地 AccurateSalamander 离线渲染音轨...", 93)
        dll_path = resolve_path(root, sf["dll"])
        sfz_path = resolve_path(root, sf["file"])
        yamaha_wav = out_dir / "preview_yamaha.wav"
        render_yamaha_wav(out_dir, root, dll_path, sfz_path, yamaha_wav)
        shutil.copyfile(yamaha_wav, wav_out)
        replace_blend_audio(blender_exe, blend_out, wav_out, env)

    audit_ok = True
    if req.get("run_audit", True):
        emit_event("核验成品动画", "运行官方 blend_audit.py 检查琴键、踏板与音画同步...", 96)
        audit_script = root / "upstream" / "pianist" / "checks" / "blend_audit.py"
        audit_res = subprocess.run(
            [str(blender_exe), "-b", str(blend_out), "--python-exit-code", "1", "--python", str(audit_script), "--", str(out_dir)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write("\n=== BLEND_AUDIT ===\n" + audit_res.stdout + "\n" + audit_res.stderr + "\n")
        audit_ok = audit_res.returncode == 0
        if not audit_ok:
            raise RuntimeError(f"blend_audit 核验未通过（退出码 {audit_res.returncode}），请查看 {log_file}")

    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    listening = report.get("listening", {})
    native_check = report.get("blender", {}).get("native_check", {})
    elapsed = round(time.perf_counter() - t0, 1)

    emit_event("生成完成", f"总耗时 {elapsed} 秒，可在 Blender 中打开成品", 100)
    return {
        "ok": True,
        "api_version": 2,
        "algorithm": req["algorithm"]["id"],
        "algorithm_name": req["algorithm"]["name"],
        "scene": scene["id"],
        "soundfont": sf["id"],
        "blend_path": str(blend_out),
        "wav_path": str(wav_out),
        "report_path": str(report_path),
        "log_path": str(log_file),
        "elapsed_seconds": elapsed,
        "summary": {
            "source_notes": listening.get("source_notes"),
            "played_notes": listening.get("played"),
            "omitted_notes": listening.get("omitted"),
            "omitted_ratio": listening.get("omitted_ratio"),
            "worst_pad_difference_mm": native_check.get("worst_pad_difference_mm"),
            "audit_ok": audit_ok,
        },
    }
