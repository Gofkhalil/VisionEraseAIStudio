"""Exercise the same HTTP routes as the browser, including two corrections, cancellation and export."""

import argparse
import shutil
import time
from pathlib import Path
from fastapi.testclient import TestClient
from backend.api import app
from backend.common import STORE, write
from evaluation.scenes import make_video, sequence
from evaluation.metrics import segmentation
from processing.media import image
from backend.common import pic
import numpy as np
import av


def exercise(dest, neural, n=6, qualification=False):
    from processing.media import probe

    dest.mkdir(parents=True, exist_ok=True)
    w, h = (640, 360) if qualification else (192, 128)
    if qualification:
        n = 17
    path = dest / "original.mp4"
    make_video(path, n=n, w=w, h=h)
    with TestClient(app) as c:

        def checked(r):
            r.raise_for_status()
            return r.json()

        with path.open("rb") as f:
            sid = checked(
                c.post("/api/sessions", files={"video": ("demo.mp4", f, "video/mp4")})
            )["id"]
        url = "/api/sessions/" + sid

        def wait():
            start = time.monotonic()
            while time.monotonic() - start < 900:
                s = checked(c.get(url))
                if not s["busy"]:
                    if s["last_error"]:
                        raise RuntimeError(s["last_error"])
                    return s
                time.sleep(0.2)
            raise TimeoutError("Le worker a dépassé 15 minutes.")

        state = wait()
        assert state["meta"]["count"] == n
        assert c.post(url + "/render", json={}).status_code == 409
        assert c.get(url + "/video/preview").status_code == 200
        frame = n // 2
        center = list(sequence(68, n, w, h))[frame][3]
        checked(
            c.post(
                url + "/segment",
                json={"frame": frame, "points": [[*center, 1], [5, 5, 0]]},
            )
        )
        wait()
        fixture = list(sequence(68, n, w, h))

        def anchor_iou():
            anchor = checked(c.get(url))["anchors"][str(frame)]
            mask = image(pic(STORE / sid / anchor["job"], frame), True) > 0
            return segmentation(mask, fixture[frame][2])["iou"]

        first_iou = anchor_iou()
        if first_iou < 0.80:
            checked(
                c.post(
                    url + "/segment",
                    json={
                        "frame": frame,
                        "points": [[*center, 1], [5, 5, 0]],
                        "contour": "large",
                    },
                )
            )
            wait()
        reviewed_iou = anchor_iou()
        assert reviewed_iou > 0.80, (
            f"Le masque de la démo couvre mal l’objet : IoU={reviewed_iou:.3f}"
        )
        checked(c.post(url + "/track"))
        s = wait()
        assert s["track"] and c.get(url + "/frame/0").status_code == 200
        # Amend another frame with a brush, invalidate stale tracking, then re-propagate.
        checked(c.post(url + "/segment", json={"frame": 0, "brush": [[2, 2, 0, 2]]}))
        s = wait()
        assert s["track"] is None and not s["accepted"]
        checked(c.post(url + "/track"))
        wait()
        checked(c.post(url + "/preview", json={"method": "adaptive"}))
        preview = wait()
        assert (
            preview["preview"] and c.get(url + "/frame/0?final=true").status_code == 200
        )
        checked(c.post(url + "/accept"))
        opts = {
            "engine": "propainter" if neural else "neighbors",
            "mode": "quality" if qualification else "fast",
            "method": "adaptive",
        }
        checked(c.post(url + "/render", json=opts))
        s = wait()
        r = c.get(url + "/video/download")
        r.raise_for_status()
        (dest / "resultat.mp4").write_bytes(r.content)
        assert s["verified"]["frames"] == n and s["verified"]["audio_tracks"] == 1
        assert probe(dest / "resultat.mp4")["streams"][0]["width"] == w
        quality = {}
        for label, file in (("source", path), ("rendu", dest / "resultat.mp4")):
            errors = []
            with av.open(str(file)) as decoder:
                for i, video_frame in enumerate(decoder.decode(video=0)):
                    clean, _, truth, _ = fixture[i]
                    error = (
                        video_frame.to_ndarray(format="bgr24").astype(float) - clean
                    ) / 255.0
                    errors.append(float(np.mean(error[truth] ** 2)))
            quality[label + "_psnr_roi"] = -10 * float(
                np.log10(max(np.mean(errors), 1e-12))
            )
        quality.update(iou_clic_initial=first_iou, iou_apres_revue=reviewed_iou)
        assert quality["rendu_psnr_roi"] > quality["source_psnr_roi"] + 1, (
            "Le rendu ne reconstruit pas suffisamment la zone de démonstration."
        )
        checked(c.post(url + "/render", json=opts))
        checked(c.post(url + "/cancel"))
        for _ in range(200):
            ss = checked(c.get(url))
            if not ss["busy"]:
                break
            time.sleep(0.1)
        assert not ss["busy"] and ss["render"] == s["render"] and ss["last_error"]
        write(
            dest / "verification.json",
            dict(
                engine=opts["engine"],
                verified=s["verified"],
                metrics=s["metrics"],
                images_cles=2,
                quality=quality,
                cancellation_preserved_export=True,
            ),
        )
    shutil.rmtree(STORE / sid, ignore_errors=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    p.add_argument("--neural", action="store_true")
    p.add_argument("--qualification", action="store_true")
    p.add_argument("--frames", type=int, default=6)
    a = p.parse_args()
    exercise(a.out, a.neural, a.frames, a.qualification)
