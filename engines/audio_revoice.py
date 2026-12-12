"""Optional Yamaha C5 SFZ revoicing using the existing local sfizz.dll + AccurateSalamander (read-only)."""
from __future__ import annotations

import ctypes as C
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

RATE = 48000
BLOCK = 1024


class SfizzSynth:
    def __init__(self, dll_path: Path, sfz_name: str):
        self.dll = C.CDLL(str(dll_path))
        d = self.dll
        p = C.c_void_p
        i = C.c_int
        for name, (args, res) in {
            "sfizz_create_synth": ([], p),
            "sfizz_free": ([p], None),
            "sfizz_set_sample_rate": ([p, C.c_float], None),
            "sfizz_set_samples_per_block": ([p, i], None),
            "sfizz_set_num_voices": ([p, i], None),
            "sfizz_enable_freewheeling": ([p], None),
            "sfizz_load_file": ([p, C.c_char_p], C.c_bool),
            "sfizz_get_num_preloaded_samples": ([p], C.c_size_t),
            "sfizz_send_note_on": ([p, i, i, i], None),
            "sfizz_send_note_off": ([p, i, i, i], None),
            "sfizz_send_cc": ([p, i, i, i], None),
            "sfizz_render_block": ([p, C.POINTER(C.POINTER(C.c_float)), i, i], None),
        }.items():
            fn = getattr(d, name)
            fn.argtypes = args
            fn.restype = res
        self.s = d.sfizz_create_synth()
        if not self.s:
            raise RuntimeError("无法初始化本地 sfizz 音源实例。")
        try:
            d.sfizz_set_samples_per_block(self.s, BLOCK)
            d.sfizz_set_sample_rate(self.s, RATE)
            d.sfizz_set_num_voices(self.s, 512)
            d.sfizz_enable_freewheeling(self.s)
            if not d.sfizz_load_file(self.s, sfz_name.encode("utf-8")):
                raise ValueError(f"无法加载 SFZ 音色文件：{sfz_name}")
            if d.sfizz_get_num_preloaded_samples(self.s) == 0:
                raise ValueError("SFZ 音色未加载到采样，请检查 AccurateSalamander WAV 目录。")
        except BaseException:
            self.close()
            raise
        self.buf = np.zeros((2, BLOCK), dtype=np.float32)
        self.ptrs = (C.POINTER(C.c_float) * 2)(*(row.ctypes.data_as(C.POINTER(C.c_float)) for row in self.buf))

    def close(self):
        if getattr(self, "s", None):
            self.dll.sfizz_free(self.s)
            self.s = None

    def event(self, delay: int, kind: str, a: int, b: int):
        getattr(self.dll, "sfizz_send_" + kind)(self.s, delay, a, b)

    def block(self, n: int) -> np.ndarray:
        self.dll.sfizz_render_block(self.s, self.ptrs, 2, n)
        return self.buf[:, :n].T


def render_yamaha_wav(run_dir: Path, root: Path, dll_path: Path, sfz_path: Path, out_wav: Path) -> int:
    """Render Yamaha C5 WAV matching v2 plan.json, cut releases, and intro lead-in silence."""
    sys.path.insert(0, str(root / "upstream" / "pianist"))
    from midi_input.damper_open_tail import DamperClock

    timeline = json.loads((run_dir / "inputs" / "timeline.json").read_text(encoding="utf-8"))
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    lead = float(report.get("intro_seconds", 0.0))

    with wave.open(str(run_dir / "preview.wav"), "rb") as w:
        total_seconds = w.getnframes() / w.getframerate()
    music_duration = max(0.5, total_seconds - lead)

    source = {n["id"]: n for n in timeline["notes"]}
    clock = DamperClock(timeline)
    cuts = {}
    wanted = set()
    for n in plan["notes"]:
        nid = n["id"]
        wanted.add(nid)
        raw = source[nid]
        c = clock.release_contract(raw, n["physical_release"])
        if c["model_resolved"] and not c["damping_compatible"]:
            cuts[nid] = n["physical_release"]

    order = {f"{e['track']}:{e['order']}": i for i, e in enumerate(timeline["events"])}
    events = []
    count = 0
    for nid in wanted:
        n = source[nid]
        if n["start"] >= music_duration:
            continue
        count += 1
        events.append((n["start"], order[n["source_event"]], n["channel"], "note_on", n["pitch"], max(1, n["velocity"])))
        off = cuts.get(nid, n["end"])
        events.append((off, order[n["note_off_event"]] if off == n["end"] else len(order), n["channel"], "note_off", n["pitch"], 0))
    channels = {e[2] for e in events}
    for idx, e in enumerate(timeline["events"]):
        m = e["message"]
        if m["type"] != "control_change" or m["channel"] not in channels:
            continue
        if m["control"] == 64 or (m["control"] == 121 and m["value"] == 0):
            val = 127 if m["control"] == 64 and m["value"] >= 64 else 0
            events.append((e["seconds"], idx, m["channel"], "cc", 64, val))
    events.sort(key=lambda e: (e[0], e[1]))

    latency = 0.015 if sfz_path.parent.name in ("sfz_daw", "sfz_minimum") else 0.0
    preroll = round(0.05 * RATE)
    advance = round(latency * RATE)
    scheduled = [(max(0, round(t * RATE) + preroll - advance), ch, kind, a, b) for t, _, ch, kind, a, b in events]

    music_frames = math.ceil(music_duration * RATE)
    audio = np.zeros((music_frames + preroll, 2), dtype=np.float32)
    synths: dict[int, SfizzSynth] = {}
    old_cwd = Path.cwd()
    try:
        # sfizz narrow-path workaround on Windows with non-ASCII parent folders
        os.chdir(sfz_path.parent)
        for ch in sorted({e[1] for e in scheduled}):
            synths[ch] = SfizzSynth(dll_path, sfz_path.name)
        cursor = 0
        for start in range(0, len(audio), BLOCK):
            n = min(BLOCK, len(audio) - start)
            while cursor < len(scheduled) and scheduled[cursor][0] < start + n:
                sample, ch, kind, a, b = scheduled[cursor]
                synths[ch].event(sample - start, kind, a, b)
                cursor += 1
            for synth in synths.values():
                audio[start:start + n] += synth.block(n)
    finally:
        for synth in synths.values():
            synth.close()
        os.chdir(old_cwd)

    audio = audio[preroll:]
    peak = float(np.abs(audio).max())
    if not np.isfinite(audio).all() or peak < 1e-7:
        raise ValueError("雅马哈 C5 渲染结果异常或静音。")
    audio = audio * (0.88 / peak)
    if lead > 0:
        audio = np.pad(audio, ((round(lead * RATE), 0), (0, 0)))

    tmp = out_wav.with_suffix(".pending.wav")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.clip(audio * 32767.0, -32768, 32767).astype("<i2").tobytes())
    tmp.replace(out_wav)
    return count


def render_fazioli_wav(run_dir: Path, root: Path, fluidsynth_exe: Path, sf2_path: Path, out_wav: Path) -> int:
    """Render Fazioli F308 WAV using upstream FluidSynth audio module."""
    os.environ["PIANOMOTION_FLUIDSYNTH"] = str(fluidsynth_exe)
    os.environ["PIANOMOTION_SOUNDFONT"] = str(sf2_path)
    sys.path.insert(0, str(root / "upstream" / "pianist"))
    from midi_input.damper_open_tail import DamperClock
    from planner import audio as up_audio

    up_audio.FLUIDSYNTH = fluidsynth_exe
    up_audio.SOUNDFONT = sf2_path

    timeline = json.loads((run_dir / "inputs" / "timeline.json").read_text(encoding="utf-8"))
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    lead = float(report.get("intro_seconds", 0.0))

    with wave.open(str(run_dir / "preview.wav"), "rb") as w:
        total_seconds = w.getnframes() / w.getframerate()
    music_duration = max(0.5, total_seconds - lead)

    source = {n["id"]: n for n in timeline["notes"]}
    clock = DamperClock(timeline)
    cuts = {}
    wanted = []
    for n in plan["notes"]:
        nid = n["id"]
        wanted.append(nid)
        raw = source[nid]
        c = clock.release_contract(raw, n["physical_release"])
        if c["model_resolved"] and not c["damping_compatible"]:
            cuts[nid] = n["physical_release"]
    return int(up_audio.render(timeline, wanted, out_wav, duration=music_duration, cut_releases=cuts, lead=lead))


def run_revoice_job(req: dict, root: Path) -> dict:
    """Re-render soundtrack of an existing run directory and repack into performer.blend."""
    import shutil
    import time
    from engines.protocol import emit_event, resolve_path

    t0 = time.perf_counter()
    run_dir: Path = req["run_dir"]
    reg = req["registry"]
    sf = req["soundfont"]
    blend_out = run_dir / "performer.blend"
    wav_out = run_dir / "preview.wav"
    if not (run_dir / "inputs" / "timeline.json").is_file():
        raise FileNotFoundError(f"成品目录缺少 inputs/timeline.json，无法重新配音：{run_dir}")

    blender_exe = resolve_path(root, reg["blender_exe"], "BLENDER_EXE")
    default_scene = next((s for s in reg["scenes"] if s["id"] == reg.get("default_scene")), reg["scenes"][0])
    env = os.environ.copy()
    if reg.get("blender_user_resources"):
        env["BLENDER_USER_RESOURCES"] = str(resolve_path(root, reg["blender_user_resources"], "BLENDER_USER_RESOURCES"))
    env["PIANOMOTION_RIG"] = str(resolve_path(root, default_scene["rig"]))
    for k in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_PLATFORM", "PYTHONHOME"):
        env.pop(k, None)

    emit_event("渲染新音源", f"正在用 {sf['name']} 离线渲染音轨...", 25)
    tmp_wav = run_dir / f"preview_{sf['id']}.wav"
    if sf["engine"] == "sfizz":
        count = render_yamaha_wav(run_dir, root, resolve_path(root, sf["dll"]), resolve_path(root, sf["file"]), tmp_wav)
    else:
        count = render_fazioli_wav(run_dir, root, resolve_path(root, sf["fluidsynth"]), resolve_path(root, sf["file"]), tmp_wav)
    shutil.copyfile(tmp_wav, wav_out)

    emit_event("打包进 Blender", "正在替换 performer.blend 中的音频轨道...", 70)
    replace_blend_audio(blender_exe, blend_out, wav_out, env)

    audit_ok = True
    if req.get("run_audit", True):
        emit_event("核验音画同步", "运行官方 blend_audit.py...", 88)
        audit_script = root / "upstream" / "pianist" / "checks" / "blend_audit.py"
        res = subprocess.run(
            [str(blender_exe), "-b", str(blend_out), "--python-exit-code", "1", "--python", str(audit_script), "--", str(run_dir)],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        audit_ok = res.returncode == 0
        if not audit_ok:
            raise RuntimeError(f"换音色后 blend_audit 核验失败：\n{res.stdout}\n{res.stderr}")

    elapsed = round(time.perf_counter() - t0, 1)
    emit_event("换音色完成", f"已切换为 {sf['name']}（耗时 {elapsed} 秒）", 100)
    return {
        "ok": True,
        "api_version": 2,
        "task": "revoice",
        "soundfont": sf["id"],
        "soundfont_name": sf["name"],
        "blend_path": str(blend_out),
        "wav_path": str(wav_out),
        "elapsed_seconds": elapsed,
        "summary": {"played_notes": count, "source_notes": count, "audit_ok": audit_ok},
    }


def replace_blend_audio(blender_exe: Path, blend_path: Path, wav_path: Path, env: dict[str, str]) -> None:
    """Pack a replacement WAV into performer.blend starting at frame 1."""
    helper = blend_path.parent / "_replace_audio.py"
    helper.write_text(
        "import bpy, sys\n"
        "wav = sys.argv[sys.argv.index('--') + 1]\n"
        "scene = bpy.context.scene\n"
        "if scene.sequence_editor is None:\n"
        "    scene.sequence_editor_create()\n"
        "seq = scene.sequence_editor\n"
        "strips = getattr(seq, 'strips', None) or seq.sequences\n"
        "for s in list(strips):\n"
        "    if s.type == 'SOUND':\n"
        "        strips.remove(s)\n"
        "for snd in list(bpy.data.sounds):\n"
        "    if snd.users == 0:\n"
        "        bpy.data.sounds.remove(snd)\n"
        "strip = strips.new_sound('preview', wav, 1, 1)\n"
        "strip.sound.pack()\n"
        "scene.use_audio = True\n"
        "scene.sync_mode = 'AUDIO_SYNC'\n"
        "bpy.ops.wm.save_mainfile()\n",
        encoding="utf-8",
    )
    try:
        res = subprocess.run(
            [str(blender_exe), "-b", str(blend_path), "--python-exit-code", "1", "--python", str(helper), "--", str(wav_path)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"替换 Blender 音轨失败：\n{res.stdout}\n{res.stderr}")
    finally:
        helper.unlink(missing_ok=True)
