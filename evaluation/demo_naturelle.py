"""Real-object illustration with DAVIS masks for segmentation measurement and no clean-background metric."""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend.api import app
from backend.common import STORE, pic, write
from evaluation.metrics import segmentation
from processing.media import image, dump_image


def demo(root, out):
    name = "blackswan"
    n = 8
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        files = sorted((root / "JPEGImages/480p" / name).glob("*.jpg"))[: 2 * n : 2]
        if len(files) != n:
            raise ValueError("Huit images espacées de deux nécessaires")
        truth = []
        for i, path in enumerate(files):
            f = image(path)
            h, w = f.shape[:2]
            size = (320, round(h * 320 / w / 2) * 2)
            dump_image(pic(temp, i), cv2.resize(f, size, interpolation=cv2.INTER_AREA))
            label = np.array(
                Image.open(root / "Annotations/480p" / name / (path.stem + ".png"))
            )
            truth.append(cv2.resize(label, size, interpolation=cv2.INTER_NEAREST) == 1)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-framerate",
                "12",
                "-i",
                str(temp / "%06d.png"),
                "-frames:v",
                str(n),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                str(out / "original.mp4"),
            ],
            check=True,
        )
    with TestClient(app) as c:

        def get(resp):
            resp.raise_for_status()
            return resp.json()

        with (out / "original.mp4").open("rb") as f:
            sid = get(
                c.post("/api/sessions", files={"video": ("cygne.mp4", f, "video/mp4")})
            )["id"]
        base = "/api/sessions/" + sid

        def wait():
            limit = time.monotonic() + 900
            while time.monotonic() < limit:
                s = get(c.get(base))
                if not s["busy"]:
                    if s["last_error"]:
                        raise RuntimeError(s["last_error"])
                    return s
                time.sleep(0.25)
            raise TimeoutError("Délai du worker dépassé")

        wait()
        _, _, _, xy = cv2.minMaxLoc(
            cv2.distanceTransform(truth[0].astype(np.uint8), cv2.DIST_L2, 5)
        )
        get(c.post(base + "/segment", json={"frame": 0, "points": [[*xy, 1]]}))
        wait()
        get(c.post(base + "/track"))
        s = wait()
        scores = [
            segmentation(image(pic(STORE / sid / s["track"], i), True) > 0, truth[i])[
                "iou"
            ]
            for i in range(n)
        ]
        get(c.post(base + "/accept"))
        get(
            c.post(
                base + "/render",
                json={
                    "mode": "fast",
                    "engine": "propainter",
                    "method": "fixed",
                    "fixed": 3,
                },
            )
        )
        s = wait()
        r = c.get(base + "/video/download")
        r.raise_for_status()
        (out / "resultat.mp4").write_bytes(r.content)
        write(
            out / "protocole.json",
            dict(
                source="DAVIS 2017 blackswan",
                indices=[p.stem for p in files],
                fps_demo=12,
                instance=1,
                click=xy,
                mask="fixed 3px",
                engine="ProPainter",
                iou=scores,
                mean_iou=float(np.mean(scores)),
                reference_fond_disponible=False,
                verified=s["verified"],
                metrics=s["metrics"],
            ),
        )
        import shutil

        shutil.rmtree(STORE / sid, ignore_errors=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(out / "original.mp4"),
            "-i",
            str(out / "resultat.mp4"),
            "-filter_complex",
            "hstack",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(out / "comparaison.mp4"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-ss",
            "0.25",
            "-i",
            str(out / "comparaison.mp4"),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out / "comparaison.jpg"),
        ],
        check=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis", required=True, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    demo(args.davis, args.out)
