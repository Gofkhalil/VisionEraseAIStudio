"""Evaluate SAM tracking with a single deterministic oracle positive click and no corrective clicks."""

import argparse, tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from backend.common import pic, write
from models.runtime import runtime
from models.segment import Segmenter, save_mask
from processing.media import dump_image, image
from evaluation.metrics import segmentation
from training.train import partitions, save_csv


def evaluate(args):
    s = Segmenter(runtime())
    rows = []
    args.out.mkdir(exist_ok=True, parents=True)
    refiner = None
    if args.refiner:
        import torch
        from training.refiner import Refiner, refine

        refiner = Refiner().to(s.device).eval()
        refiner.load_state_dict(
            torch.load(args.refiner, map_location=s.device, weights_only=True)
        )
    names = partitions(args.davis, 68)[args.split][: args.sequences]
    for name in names:
        fr = sorted((args.davis / "JPEGImages/480p" / name).glob("*.jpg"))[
            : args.frames
        ]
        gt = args.davis / "Annotations/480p" / name
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            work = tmp / "work"
            work.mkdir()
            res = tmp / "res"
            res.mkdir()
            for i, path in enumerate(fr):
                dump_image(pic(work, i, "jpg"), image(path))
            lab = np.array(Image.open(gt / (fr[0].stem + ".png")))
            ids, counts = np.unique(lab[(lab > 0) & (lab < 255)], return_counts=True)
            if not len(ids):
                raise ValueError("Image initiale sans instance annotée.")
            obj = ids[counts.argmax()]
            _, _, _, xy = cv2.minMaxLoc(
                cv2.distanceTransform((lab == obj).astype(np.uint8), cv2.DIST_L2, 5)
            )
            initial = s.click(pic(work, 0, "jpg"), [(*xy, 1)])
            save_mask(tmp, 0, initial)
            s.propagate(work, {0: pic(tmp, 0)}, res, len(fr), lambda *_: None)
            for i, path in enumerate(fr):
                label = np.array(Image.open(gt / (path.stem + ".png")))
                raw = image(pic(res, i), True) > 0
                row = dict(
                    sequence=name,
                    frame=i,
                    instance=int(obj),
                    **segmentation(raw, label == obj, label != 255),
                )
                if refiner is not None:
                    updated = (
                        refine(refiner, s.device, image(pic(work, i, "jpg")), raw)
                        if i
                        else raw
                    )
                    row.update(
                        {
                            "refined_" + k: v
                            for k, v in segmentation(
                                updated, label == obj, label != 255
                            ).items()
                        }
                    )
                rows.append(row)
    save_csv(args.out / "suivi.csv", rows)
    write(
        args.out / "summary.json",
        dict(
            split=args.split,
            sequences=names,
            frames=len(rows),
            protocol="first annotated instance by area, single oracle interior click",
            scores={
                k: float(np.mean([r[k] for r in rows]))
                for k in rows[0]
                if k not in ("sequence", "frame", "instance")
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--davis", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--refiner", type=Path)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--sequences", type=int, default=3)
    p.add_argument("--split", choices=["val", "test"], default="val")
    evaluate(p.parse_args())
