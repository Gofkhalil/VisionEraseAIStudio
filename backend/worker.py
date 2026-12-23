"""One isolated worker per job. A stage is published only after all its checks pass."""

import argparse
import csv
import time
from pathlib import Path
import cv2
import numpy as np
from backend.common import PROPAINTER_DECODER, ROOT, pic, read, write
from processing.media import acquire, image, dump_image, export
from processing.masks import process
from processing.restore import restore


def run(job):
    request = read(job / "request.json")
    kind = request["kind"]
    state = request["state"]
    p = request["params"]
    session = job.parent
    media = session / state["media"] if state.get("media") else None
    meta = read(media / "meta.json") if media else {}
    src = session / "original.mp4"
    n = meta.get("count", 0)
    clock = time.perf_counter()
    timings = {}
    last = 0.0
    last_label = ""
    device = None

    def progress(done, total, label):
        nonlocal last, last_label
        now = time.monotonic()
        if now - last > 0.18 or done == total or label != last_label:
            write(job / "progress.json", dict(done=done, total=total, label=label))
            last = now
            last_label = label

    def mark(k):
        nonlocal clock
        t = time.perf_counter()
        timings[k] = t - clock
        clock = t

    cv2.setNumThreads(1)
    if kind == "import":
        acquire(src, job, progress, keep_full=False)
        mark("import_s")
        result = dict(media=job.name)
    elif kind == "segment":
        from models.runtime import runtime
        from models.segment import Segmenter

        i = p["frame"]
        frame = pic(media / "work", i, "jpg")
        record = state["anchors"].get(str(i), {})
        preprocessing = p.get("preprocessing") or state.get("preprocessing", "none")
        existing = record.get("job") or state.get("track")
        brush_only = (
            bool(p["brush"])
            and record.get("points") == p["points"]
            and record.get("contour", "auto") == p.get("contour", "auto")
            and record.get("preprocessing", "none") == preprocessing
        )
        if p["points"] and not brush_only:
            device = runtime()
            seg = Segmenter(device, preprocessing=preprocessing)
            mask = seg.click(frame, p["points"], p.get("contour", "auto"))
            if p["append"] and existing:
                mask |= image(pic(session / existing, i), True) > 0
        elif existing:
            mask = image(pic(session / existing, i), True) > 0
        else:
            mask = np.zeros((meta["work_height"], meta["work_width"]), bool)
        u = mask.astype(np.uint8)
        protect = np.zeros_like(u)
        if record and (brush_only or p["append"] or not p["points"]):
            protect = image(session / record["job"] / "protect.png", True) // 255
        for x, y, sign in p["points"]:
            if not sign:
                cv2.circle(protect, (x, y), 2, 1, -1)
            else:
                cv2.circle(protect, (x, y), 2, 0, -1)
        for x, y, add, r in p["brush"]:
            cv2.circle(u, (x, y), r, int(add), -1)
            cv2.circle(protect, (x, y), r, 1 - int(add), -1)
        u[protect > 0] = 0
        if not u.any() and not p["absent"]:
            raise ValueError(
                "Masque vide. Ajouter un point sur l’objet, peindre le masque ou confirmer l’occultation."
            )
        if p["absent"]:
            u[:] = 0
        dump_image(pic(job, i), u * 255)
        dump_image(job / "protect.png", protect * 255)
        result = dict(
            frame=i,
            preprocessing=preprocessing,
            anchor=dict(
                job=job.name,
                points=p["points"],
                contour=p.get("contour", "auto"),
                preprocessing=preprocessing,
                fraction=float(u.mean()),
            ),
        )
        mark("segmentation_s")
    elif kind == "track":
        from models.runtime import runtime
        from models.segment import Segmenter

        device = runtime()
        seg = Segmenter(device, preprocessing=state.get("preprocessing", "none"))
        anchors = {
            int(i): pic(session / a["job"], int(i)) for i, a in state["anchors"].items()
        }
        seg.propagate(media / "work", anchors, job, n, progress)
        flags = []
        old = None
        for i in range(n):
            m = image(pic(job, i), True) > 0
            area = int(m.sum())
            if not area or (old and (area / old > 1.8 or area / old < 0.55)):
                flags.append(i)
            old = area
        result = dict(track=job.name, flags=flags)
        mark("tracking_s")
    elif kind in ("preview", "render"):
        from models.runtime import runtime
        from models.inpaint import Painter
        import torch

        masks = job / "masks"
        frames = job / "frames"
        masks.mkdir()
        previous = None
        refiner = None
        if p["refine"]:
            from training.refiner import Refiner, refine

            device = runtime()
            refiner = Refiner().to(device)
            ckpt = ROOT / "outputs/training/best.pt"
            if not ckpt.exists():
                ckpt = ROOT / "examples/refinement/best.pt"
            refiner.load_state_dict(
                torch.load(ckpt, map_location=device, weights_only=True)
            )
            refiner.eval()
        with (job / "mask_statistics.csv").open("w", newline="") as f:
            rows = csv.DictWriter(
                f, fieldnames=["frame", "radius", "speed", "instability", "blur"]
            )
            rows.writeheader()
            for i in range(n):
                fg = image(pic(session / state["track"], i), True) > 0
                a = state["anchors"].get(str(i))
                current = image(pic(media / "work", i, "jpg"))
                if refiner and not a:
                    fg = refine(refiner, device, current, fg)
                guard = (
                    image(session / a["job"] / "protect.png", True) > 0 if a else None
                )
                final, stable, stats = process(
                    current,
                    fg,
                    previous,
                    p["method"],
                    p["fixed"],
                    p["max_radius"],
                    guard,
                    p["erosion"],
                )
                previous = (current, fg, stable)
                dump_image(pic(masks, i), final.astype(np.uint8) * 255)
                rows.writerow(dict(frame=i, **stats))
                progress(i + 1, n, "Préparation des masques")
        del refiner
        if device is not None and device.type == "cuda":
            torch.cuda.empty_cache()
        mark("masks_s")
        if kind == "preview":
            result = dict(preview=job.name)
        else:
            frames.mkdir()
            model = None
            engine = p["engine"]
            if engine in ("propainter", "propainter_finetuned"):
                device = device or runtime()
                progress(0, 0, "Chargement de ProPainter")
                decoder_path = PROPAINTER_DECODER if engine == "propainter_finetuned" else None
                model = Painter(device, decoder_path=decoder_path)
                engine = "propainter"
            if engine == "reference":
                from processing.reference import restore_reference

                restore_reference(media, masks, frames, meta, p["native"], p["reference_frame"], progress)
            else:
                restore(
                    media,
                    masks,
                    frames,
                    meta,
                    p["mode"],
                    engine,
                    p["native"],
                    progress,
                    model,
                )
            if device is not None and device.type == "cuda":
                torch.cuda.synchronize()
            mark("reconstruction_s")
            del model
            verified = export(src, frames, meta, job, progress)
            mark("export_s")
            result = dict(render=job.name, preview=None, verified=verified)
            import shutil

            shutil.rmtree(frames)
    else:
        raise ValueError("Étape inconnue")
    if device is not None and device.type == "cuda":
        import torch

        gpu = dict(
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            device=torch.cuda.get_device_name(),
        )
    else:
        gpu = dict(allocated_gib=None, reserved_gib=None, device="CPU")
    write(job / "commit.json", dict(result=result, timings=timings, gpu=gpu))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    job = ap.parse_args().job
    try:
        run(job)
    except Exception as exc:
        write(job / "failure.json", dict(message=str(exc), type=type(exc).__name__))
        raise
