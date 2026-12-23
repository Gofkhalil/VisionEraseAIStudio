"""Paths and atomic data exchange shared by the API and isolated workers."""

import json
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.getenv("VISIONERASE_OUTPUTS", ROOT / "outputs")).resolve()
ASSETS = Path(os.getenv("VISIONERASE_ASSETS", ROOT / "assets")).resolve()
PROPAINTER_DECODER = ROOT / "outputs/propainter_finetune/best_decoder.pt"
CFG = json.loads((ROOT / "configs/studio.json").read_text())
MANIFEST = json.loads((ROOT / "configs/models.json").read_text())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        name = f.name
    try:
        for attempt in range(12):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(0.015 * (attempt + 1))
    finally:
        Path(name).unlink(missing_ok=True)


def pic(folder, i, ext="png"):
    return Path(folder) / f"{i:06d}.{ext}"
