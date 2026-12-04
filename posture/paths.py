"""Resolve release resources and the caller's local character calibration."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("PIANOMOTION_ASSET_DATA", ROOT / "calibration")).resolve()
