"""Paired ablation, on held-out procedural scenes or known clean DAVIS frames with a synthetic occluder."""

import argparse
import json
import tempfile
import time
from pathlib import Path
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from backend.common import CFG, pic, write
from evaluation.metrics import reconstruction, segmentation, temporal
from evaluation.scenes import sequence
from evaluation.resources import ResourceSample
from processing.masks import process, morph
from processing.media import image, dump_image
from processing.restore import restore
from training.train import save_csv, partitions

SEEDS = {"val": [17, 29, 43], "test": [101, 203, 307]}
METHODS = ("raw", "fixed", "adaptive")


def clip(seq_seed, n, natural=None):
    if natural:
        files = sorted(natural.glob("*.jpg"))
        n = min(len(files), n)
    for j, (clean, obs, truth, center) in enumerate(sequence(seq_seed, n)):
        if natural:
            bg = cv2.resize(image(files[j]), (256, 160), interpolation=cv2.INTER_AREA)
            obs[~truth] = bg[~truth]
            clean = bg
        # Same imperfect input for all methods. Deterministic radius and slight boundary jitter.
        shift = int(round(np.sin(j * 0.9 + seq_seed)))
        coarse = morph(truth, -(1 + (j + seq_seed) % 3))
        coarse = (
            cv2.warpAffine(
                coarse.astype(np.uint8),
                np.float32([[1, 0, shift], [0, 1, 0]]),
                truth.shape[::-1],
            )
            > 0
        )
        yield clean, obs, truth, coarse


def comparison_video(folder, path, n):
    import subprocess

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
            "-frames:v",
            str(n),
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        check=True,
    )


def avg(seq):
    finite = [v for v in seq if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def bench(args):
    d = args.out
    d.mkdir(parents=True, exist_ok=True)
    model = None
    lp = None
    if args.engine == "propainter":
        from models.runtime import runtime
        from models.inpaint import Painter

        model = Painter(runtime())
    if args.lpips:
        import lpips, torch

        lp = lpips.LPIPS(net="alex").eval()
    cv2.setNumThreads(1)
    rows = []
    perf = []
    sources = [None] * 3
    if args.davis:
        parts = partitions(args.davis, 68)
        names = parts[args.split][:3]
        sources = [args.davis / "JPEGImages/480p" / s for s in names]
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        for idx, (seed, source) in enumerate(zip(SEEDS[args.split], sources)):
            name = source.name if source else "bibliotheque-" + str(seed)
            seq = list(clip(seed, args.frames, source))
            n = len(seq)
            media = temp / str(seed)
            (media / "full").mkdir(parents=True)
            for i, (_, f, _, _) in enumerate(seq):
                dump_image(pic(media / "full", i), f)
            meta = dict(count=n, work_height=160, work_width=256)
            panels = {}
            for method in METHODS:
                masks = media / method
                frames = masks / "frames"
                frames.mkdir(parents=True)
                previous = None
                with ResourceSample(model.device if model else None) as resource:
                    start = time.perf_counter()
                    for i, (clean, f, t, c) in enumerate(seq):
                        final, stable, _ = process(f, c, previous, method)
                        previous = (f, c, stable)
                        dump_image(pic(masks, i), final.astype(np.uint8) * 255)
                    restore(
                        media,
                        masks,
                        frames,
                        meta,
                        args.mode,
                        args.engine,
                        True,
                        lambda *_: None,
                        model,
                    )
                elapsed = time.perf_counter() - start
                perf.append(
                    dict(
                        sequence=name,
                        method=method,
                        frames=n,
                        seconds=elapsed,
                        ram_peak_mib=resource.ram,
                        gpu_reserved_peak_gib=resource.gpu,
                        fps=n / elapsed,
                    )
                )
                last = None
                for i, (clean, obs, t, c) in enumerate(seq):
                    out = image(pic(frames, i))
                    m = image(pic(masks, i), True) > 0
                    record = dict(
                        sequence=name,
                        frame=i,
                        method=method,
                        **segmentation(m, t),
                        **reconstruction(out, clean, t),
                    )
                    record["warp_error"] = (
                        temporal(out, last, clean, seq[i - 1][0], t) if i else None
                    )
                    record["lpips_full"] = None
                    if lp is not None:

                        def tensor(im):
                            return (
                                torch.from_numpy(im[:, :, ::-1].copy())
                                .permute(2, 0, 1)[None]
                                .float()
                                / 127.5
                                - 1
                            )

                        with torch.inference_mode():
                            record["lpips_full"] = float(
                                lp(tensor(out), tensor(clean)).item()
                            )
                    rows.append(record)
                    last = out
                panels[method] = frames
            display = media / "comparison"
            display.mkdir()
            for i, (clean, obs, _, _) in enumerate(seq):
                tiles = [obs, clean] + [image(pic(panels[m], i)) for m in METHODS]
                titles = ["Entree", "Fond connu", "Original", "Fixe", "Adaptatif"]
                top = []
                for title, tile in zip(titles, tiles):
                    img = cv2.copyMakeBorder(
                        tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 44, 40)
                    )
                    cv2.putText(
                        img,
                        title,
                        (8, 17),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (245, 244, 220),
                        1,
                        cv2.LINE_AA,
                    )
                    top.append(img)
                strip = np.concatenate(top, axis=1)
                dump_image(pic(display, i), strip)
                if i == n // 2:
                    dump_image(d / (name + ".jpg"), strip)
            comparison_video(display, d / (name + ".mp4"), n)
    save_csv(d / "par_image.csv", rows)
    save_csv(d / "performances.csv", perf)
    keys = (
        "iou",
        "dice",
        "precision",
        "recall",
        "psnr_roi_db",
        "ssim_roi",
        "outside_mae",
        "warp_error",
        "lpips_full",
    )
    pooled = []
    for m in METHODS:
        for sequence_name in dict.fromkeys(r["sequence"] for r in rows):
            group = [
                r for r in rows if r["method"] == m and r["sequence"] == sequence_name
            ]
            pooled.append(
                dict(
                    method=m,
                    sequence=sequence_name,
                    **{k: avg([r[k] for r in group]) for k in keys},
                )
            )
    save_csv(d / "par_sequence.csv", pooled)
    summary = [
        dict(
            method=m,
            **{k: avg([r[k] for r in pooled if r["method"] == m]) for k in keys},
        )
        for m in METHODS
    ]
    save_csv(d / "comparaison.csv", summary)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
    for a, k, title in zip(
        ax,
        ("iou", "psnr_roi_db", "warp_error"),
        ("IoU du masque ↑", "PSNR dans l’objet (dB) ↑", "Erreur temporelle ↓"),
    ):
        a.bar(
            ["Original", "Fixe", "Adaptatif"],
            [r[k] for r in summary],
            color=["#789a90", "#52796f", "#425b32"],
        )
        a.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "comparaison.png", dpi=140)
    plt.close(fig)
    write(
        d / "protocole.json",
        dict(
            split=args.split,
            seeds=SEEDS[args.split],
            engine=args.engine,
            mode=args.mode,
            frames=args.frames,
            source="DAVIS + occultant artificiel"
            if args.davis
            else "scène procédurale",
            config=CFG[args.mode],
            device=str(model.device) if model else "CPU",
            sequence_macro=summary,
            lpips_enabled=bool(lp),
            psnr_exact_frames=sum(r["exact_roi"] for r in rows),
        ),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SEEDS, default="val")
    p.add_argument("--davis", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--engine", choices=["neighbors", "propainter"], default="propainter"
    )
    p.add_argument("--mode", choices=CFG.keys() & {"fast", "quality"}, default="fast")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--lpips", action="store_true")
    args = p.parse_args()
    if not 2 <= args.frames <= 96:
        p.error("--frames doit être compris entre 2 et 96")
    bench(args)
