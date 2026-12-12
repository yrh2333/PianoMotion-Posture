"""Versioned, dependency-free engine contract shared between GUI and solver adapters."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

API_VERSION = 2
EVENT_PREFIX = "ENGINE_EVENT "


def resolve_path(root: Path, value: str, env_override: str | None = None) -> Path:
    raw = (os.environ.get(env_override) if env_override else None) or value
    raw = str(raw or "").strip()
    if not raw:
        return Path("")
    if raw in ("python", "python3") and env_override == "PIANOMOTION_PYTHON":
        venv_py = root / ".venv" / "Scripts" / "python.exe"
        if venv_py.is_file():
            return venv_py
        return Path(sys.executable)
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    rel = root / p
    if rel.exists() or "/" in raw or "\\" in raw:
        return rel
    found = shutil.which(raw)
    return Path(found) if found else rel


def load_registry(root: Path) -> dict[str, Any]:
    path = root / "engines" / "registry.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("api_version") != API_VERSION:
        raise ValueError(f"引擎注册表版本不兼容：期望 {API_VERSION}，实际 {data.get('api_version')}")
    return data


def find_item(items: list[dict[str, Any]], item_id: str, kind: str) -> dict[str, Any]:
    for item in items:
        if item.get("id") == item_id:
            return item
    raise ValueError(f"未找到指定的{kind}：{item_id}")


def emit_event(stage: str, detail: str = "", percent: int | None = None, level: str = "info") -> None:
    payload: dict[str, Any] = {"stage": stage, "detail": detail, "level": level}
    if percent is not None:
        payload["percent"] = max(0, min(100, int(percent)))
    print(EVENT_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


def parse_event(line: str) -> dict[str, Any] | None:
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        return json.loads(line[len(EVENT_PREFIX):])
    except json.JSONDecodeError:
        return None


def validate_request(raw: dict[str, Any], root: Path) -> dict[str, Any]:
    if raw.get("api_version") != API_VERSION:
        raise ValueError(f"任务协议版本不兼容：期望 {API_VERSION}")

    registry = load_registry(root)
    task = raw.get("task", "generate")
    if task not in ("generate", "revoice"):
        raise ValueError(f"不支持的任务类型：{task}")

    soundfont = find_item(registry["soundfonts"], raw.get("soundfont") or registry["default_soundfont"], "音源")

    if task == "revoice":
        run_dir = Path(raw.get("run_dir", "")).expanduser().resolve()
        if not (run_dir / "performer.blend").is_file() or not (run_dir / "plan.json").is_file():
            raise ValueError("请选择包含 performer.blend 与 plan.json 的已有演奏成品目录。")
        return {
            "api_version": API_VERSION,
            "task": "revoice",
            "run_dir": run_dir,
            "output_dir": run_dir,
            "soundfont": soundfont,
            "run_audit": bool(raw.get("run_audit", True)),
            "registry": registry,
        }

    midi_path = Path(raw.get("midi", "")).expanduser().resolve()
    if not midi_path.is_file() or midi_path.suffix.lower() not in (".mid", ".midi"):
        raise ValueError("请选择有效的 .mid / .midi 文件。")
    with midi_path.open("rb") as f:
        if f.read(4) != b"MThd":
            raise ValueError("所选文件不是标准的 MIDI 文件（缺少 MThd 文件头）。")

    output_dir = Path(raw.get("output_dir", "")).expanduser().resolve()
    if not str(raw.get("output_dir", "")).strip():
        raise ValueError("缺少输出目录参数。")

    algorithm = find_item(registry["algorithms"], raw.get("algorithm") or registry["default_algorithm"], "算法引擎")
    if algorithm.get("status") != "ready":
        raise ValueError(f"算法“{algorithm['name']}”尚未开发完成，当前暂不可运行。")

    scene = find_item(registry["scenes"], raw.get("scene") or registry["default_scene"], "场景资产")

    workers = raw.get("workers")
    if workers is not None:
        if not isinstance(workers, int) or workers < 1 or workers > 64:
            raise ValueError("并行进程数必须为 1 到 64 的整数。")

    end_seconds = raw.get("end_seconds")
    if end_seconds is not None:
        if isinstance(end_seconds, bool) or not isinstance(end_seconds, (int, float)) or not math.isfinite(end_seconds) or end_seconds <= 0:
            raise ValueError("试跑时长必须是大于 0 的数字（秒）。")
        end_seconds = float(end_seconds)

    return {
        "api_version": API_VERSION,
        "task": "generate",
        "midi": midi_path,
        "output_dir": output_dir,
        "algorithm": algorithm,
        "scene": scene,
        "soundfont": soundfont,
        "workers": workers,
        "end_seconds": end_seconds,
        "right_track": raw.get("right_track"),
        "left_track": raw.get("left_track"),
        "run_audit": bool(raw.get("run_audit", True)),
        "registry": registry,
    }
