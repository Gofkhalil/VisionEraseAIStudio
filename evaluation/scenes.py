"""Deterministic moving occluders over a known textured background for full-reference tests."""

import subprocess
import cv2
import numpy as np
from processing.media import dump_image
from backend.common import pic


def sequence(seed, n=12, w=256, h=160):
    rng = np.random.default_rng(seed)
    texture = np.full((h + 12, w + 24, 3), (41, 54, 64), np.uint8)
    for y in range(9, h + 12, 46):
        x = -5
        while x < w + 24:
            width = int(rng.integers(5, 13))
            height = int(rng.integers(23, 39))
            c = tuple(map(int, rng.integers([37, 45, 42], [178, 191, 194])))
            cv2.rectangle(texture, (x, y + 38 - height), (x + width - 2, y + 38), c, -1)
            cv2.line(
                texture,
                (x + 2, y + 36 - height // 2),
                (x + width - 4, y + 36 - height // 2),
                (165, 174, 168),
                1,
            )
            x += width
        cv2.rectangle(
            texture, (0, y + 39), (texture.shape[1], y + 42), (85, 110, 143), -1
        )
    texture = np.uint8(
        np.clip(texture.astype(float) + rng.normal(0, 2, texture.shape), 0, 255)
    )
    for i in range(n):
        off = round(7 + 5 * np.sin(i / 8 + seed))
        clean = texture[4 : 4 + h, off : off + w].copy()
        center = (
            int(w * (0.22 + 0.54 * i / max(1, n - 1))),
            int(0.53 * h + 4 * np.sin(i / 4)),
        )
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, center, (int(0.092 * w), int(0.19 * h)), -15, 0, 360, 255, -1)
        input_ = clean.copy()
        input_[mask > 0] = (52, 71, 225)
        cv2.ellipse(
            input_,
            (center[0] - 4, center[1] - 6),
            (4, 8),
            -15,
            0,
            360,
            (103, 132, 247),
            -1,
        )
        yield clean, input_, mask > 0, center


def make_video(out, seed=68, n=12, w=256, h=160):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for i, (_, img, _, _) in enumerate(sequence(seed, n, w, h)):
            dump_image(pic(folder, i), img)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-framerate",
                "8",
                "-i",
                str(folder / "%06d.png"),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=380:sample_rate=44100",
                "-t",
                str(n / 8),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
