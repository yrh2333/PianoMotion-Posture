"""Single decoupled CLI entry point for all solver algorithms.

Usage:
    python engines/run.py --request path/to/request.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.protocol import emit_event, resolve_path, validate_request


def load_adapter(adapter_path: Path):
    spec = importlib.util.spec_from_file_location("bside_adapter", str(adapter_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载算法适配器：{adapter_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description="PianoMotion-Posture 统一演奏引擎入口")
    ap.add_argument("--request", required=True, help="JSON 任务请求文件路径")
    args = ap.parse_args()

    req_path = Path(args.request).expanduser().resolve()
    result_path: Path | None = None
    try:
        raw = json.loads(req_path.read_text(encoding="utf-8-sig"))
        req = validate_request(raw, ROOT)
        out_dir: Path = req["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        result_path = out_dir / "result.json"

        if req.get("task") == "revoice":
            from engines.audio_revoice import run_revoice_job
            result = run_revoice_job(req, ROOT)
        else:
            adapter_path = resolve_path(ROOT, req["algorithm"]["adapter"])
            adapter = load_adapter(adapter_path)
            result = adapter.run_job(req, ROOT)
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        msg = str(exc)
        emit_event("任务失败", msg, level="error")
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        if result_path is not None:
            result_path.write_text(
                json.dumps({"ok": False, "error": msg, "traceback": tb}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
