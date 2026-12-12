"""Portable UTF-8 launcher for Blender + PianoMotion-Posture (relative paths + env overrides)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
blender_exe = os.environ.get("BLENDER_EXE") or shutil.which("blender") or "blender"
venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
solver_py = os.environ.get("PIANOMOTION_PYTHON") or (str(venv_py) if venv_py.is_file() else sys.executable)

env = os.environ.copy()
defaults = {
    "PIANOMOTION_PYTHON": solver_py,
    "PIANOMOTION_RIG": str(ROOT / "cache" / "rig_v2.json"),
    "PIANOMOTION_HAND_CALIBRATION": str(ROOT / "assets" / "calibration" / "hand_calibration.json"),
    "PIANOMOTION_ENVELOPES": str(ROOT / "cache" / "pad_rom_envelopes_v2.json"),
    "PIANOMOTION_CHARACTER_SCALE": "1.05",
    "PIANOMOTION_HAND_SCALE": "1.12",
    "PIANOMOTION_BENCH_LEGS": "bench_leg,bench_leg.001,bench_leg.002,bench_leg.003",
    "PIANOMOTION_FLUIDSYNTH": str(ROOT / "upstream" / "tools" / "fluidsynth" / "bin" / "fluidsynth.exe"),
    "PIANOMOTION_SOUNDFONT": str(ROOT / "upstream" / "tools" / "fazioli" / "Dore Mark's Fazioli F308-v2.6.sf2"),
}
for k, v in defaults.items():
    env.setdefault(k, v)

raise SystemExit(subprocess.call([blender_exe, *sys.argv[1:]], env=env))
