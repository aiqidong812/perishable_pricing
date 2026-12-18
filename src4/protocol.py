from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments4" / "results"
CONFIG = OUT / "frozen_config.json"
CODE_FILES = ["data.py", "models.py"]


def code_sha256() -> str:
    h = hashlib.sha256()
    for name in CODE_FILES:
        h.update((ROOT / "src4" / name).read_bytes())
    return h.hexdigest()


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
