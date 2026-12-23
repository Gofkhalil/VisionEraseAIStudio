"""Évaluation appariée des filtres OpenCV avant la segmentation et le suivi SAM."""

import argparse
import tempfile
import time
import zlib
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from backend.common import pic, write
from evaluation.metrics import segmentation
from evaluation.paired import bootstrap_delta
from models.runtime import runtime
from models.segment import Segmenter, save_mask
from processing.masks import backward_flow, warp
from processing.media import dump_image, image
from processing.preprocessing import FILTERS, FILTER_SETTINGS, preprocess
from training.train import partitions, save_csv


CONDITIONS = ("clean", "gaussian_noise", "salt_pepper", "low_light", "motion_blur")
DEGRADATION_SETTINGS = {
    "clean": {},
    "gaussian_noise": {"sigma": 20},
    "salt_pepper": {"fraction": 0.02},
    "low_light": {"gamma": 1.8},
    "motion_blur": {"horizontal_kernel": 9},
}
SCORES = ("iou", "dice", "precision", "recall", "temporal_mask_error")
NAMES = {
    "none": "Sans filtre",
    "gaussian": "Gaussien",
    "median": "Médian",
    "bilateral": "Bilatéral",
    "clahe": "CLAHE",
    "clean": "Original",
    "gaussian_noise": "Bruit gaussien",
    "salt_pepper": "Sel et poivre",
    "low_light": "Faible lumière",
    "motion_blur": "Flou de mouvement",
}


def degrade(frame, condition, rng):
    """Dégradations synthétiques, de géométrie inchangée, pour le benchmark."""
    if condition == "clean":
        return frame.copy()
    if condition == "gaussian_noise":
        sigma = DEGRADATION_SETTINGS[condition]["sigma"]
        values = frame.astype(np.float32) + rng.normal(0, sigma, frame.shape)
        return np.rint(values).clip(0, 255).astype(np.uint8)
    if condition == "salt_pepper":
        noisy = frame.copy()
        pixels = rng.random(frame.shape[:2])
        fraction = DEGRADATION_SETTINGS[condition]["fraction"]
        noisy[pixels < fraction / 2] = 0
        noisy[(pixels >= fraction / 2) & (pixels < fraction)] = 255
        return noisy
    if condition == "low_light":
        gamma = DEGRADATION_SETTINGS[condition]["gamma"]
        lut = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
        return cv2.LUT(frame, lut)
    if condition == "motion_blur":
        length = DEGRADATION_SETTINGS[condition]["horizontal_kernel"]
        kernel = np.ones((1, length), np.float32) / length
        return cv2.filter2D(frame, -1, kernel)
    raise ValueError(f"Dégradation inconnue : {condition}")


def stable_seed(name, condition, seed):
    return np.random.default_rng(
        [seed, zlib.crc32(name.encode()), zlib.crc32(condition.encode())]
    )


def load_clip(root, name, count):
    paths = sorted((root / "JPEGImages/480p" / name).glob("*.jpg"))[:count]
    if len(paths) < count:
        raise ValueError(f"{name} : moins de {count} images.")
    labels = []
    frames = []
    for path in paths:
        label_path = root / "Annotations/480p" / name / (path.stem + ".png")
        with Image.open(label_path) as annotation:
            labels.append(np.array(annotation))
        frames.append(image(path))
        if labels[-1].shape != frames[-1].shape[:2]:
            raise ValueError(f"Dimensions image/annotation incompatibles : {path}")
    first = labels[0]
    ids, counts = np.unique(first[(first > 0) & (first < 255)], return_counts=True)
    if not len(ids):
        raise ValueError(f"{name} : image initiale sans objet annoté.")
    obj = int(ids[counts.argmax()])
    truth = [label == obj for label in labels]
    valid = [label != 255 for label in labels]
    _, _, _, point = cv2.minMaxLoc(
        cv2.distanceTransform(truth[0].astype(np.uint8), cv2.DIST_L2, 5)
    )
    return paths, frames, truth, valid, obj, point


def temporal_regions(frames, truth, valid):
    """Une même zone et un même flot de référence servent à tous les filtres."""
    regions = [None]
    for i in range(1, len(frames)):
        flow = backward_flow(frames[i], frames[i - 1])
        prior_valid = warp(valid[i - 1].astype(np.uint8), flow, True) > 0
        prior_truth = warp(truth[i - 1].astype(np.uint8), flow, True) > 0
        roi = valid[i] & prior_valid & (truth[i] | prior_truth)
        regions.append((flow, roi))
    return regions


def temporal_mask_error(pred, previous, truth, prior_truth, region):
    """Variation de l'erreur signée des masques, après alignement. Intervalle [0, 1]."""
    flow, roi = region
    if not roi.any():
        return None
    error = pred.astype(np.float32) - truth.astype(np.float32)
    old_error = previous.astype(np.float32) - prior_truth.astype(np.float32)
    return float(np.abs(error - warp(old_error, flow, True))[roi].mean() / 2)


def overlay(frame, mask):
    result = frame.copy()
    result[mask] = np.rint(0.48 * result[mask] + 0.52 * np.array([55, 220, 50]))
    return result


def mean_score(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def aggregate(rows):
    per_sequence = []
    for condition, method, name in sorted(
        {(r["condition"], r["method"], r["sequence"]) for r in rows}
    ):
        subset = [
            r for r in rows
            if (r["condition"], r["method"], r["sequence"]) == (condition, method, name)
        ]
        per_sequence.append(dict(
            condition=condition, method=method, sequence=name,
            frames=len(subset),
            **{key: mean_score(subset, key) for key in SCORES},
            tracking_iou=mean_score([r for r in subset if r["frame"] > 0], "iou"),
            filter_ms=mean_score(subset, "filter_ms"),
        ))
    return per_sequence


def summarize(per_sequence, conditions, methods, seed):
    summary = []
    for condition in conditions:
        baseline = {
            r["sequence"]: r for r in per_sequence
            if r["condition"] == condition and r["method"] == "none"
        }
        for method in methods:
            rows = [
                r for r in per_sequence
                if r["condition"] == condition and r["method"] == method
            ]
            paired = [
                {"sequence": r["sequence"], "before": baseline[r["sequence"]]["iou"],
                 "after": r["iou"]}
                for r in rows
            ]
            ci = bootstrap_delta(paired, seed, before="before", after="after") if len(rows) >= 2 else None
            lower, upper = ci["percentile_95"] if ci is not None else (None, None)
            delta = float(np.mean([r["after"] - r["before"] for r in paired]))
            summary.append(dict(
                condition=condition, method=method, sequences=len(rows),
                **{key: mean_score(rows, key) for key in (*SCORES, "tracking_iou", "filter_ms")},
                delta_iou=delta, ic95_bas=lower, ic95_haut=upper,
            ))
    return summary


def save_plot(summary, conditions, methods, path, *, metric="iou", caption=""):
    fig, ax = plt.subplots(figsize=(max(9, 2.6 * len(conditions)), 4.6), layout="constrained")
    if caption:
        fig.suptitle(caption, fontsize=11)
    x = np.arange(len(conditions))
    width = 0.85 / len(methods)
    maximum = max((r[metric] for r in summary if r[metric] is not None), default=0)
    for j, method in enumerate(methods):
        values = []
        for condition in conditions:
            row = next(r for r in summary if r["condition"] == condition and r["method"] == method)
            values.append(row[metric] if row[metric] is not None else np.nan)
        bars = ax.bar(x + (j - (len(methods) - 1) / 2) * width, values, width, label=NAMES[method])
        digits = 2 if metric == "iou" else 3
        ax.bar_label(bars, labels=["–" if np.isnan(v) else f"{v:.{digits}f}" for v in values], fontsize=7)
    ax.set_xticks(x, [NAMES[c] for c in conditions])
    ax.set_ylim(0, 1.12 if metric == "iou" else max(0.01, 1.24 * maximum))
    ax.set_ylabel("IoU moyenne (plus élevée préférable)" if metric == "iou" else "Erreur temporelle du masque (plus faible préférable)")
    ax.legend(loc="upper center", ncol=len(methods), fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_example(directory, sample, frames, degraded, truth, variants):
    """Enregistre des images et des masques PNG réels, tous au même instant."""
    directory.mkdir(parents=True, exist_ok=True)
    dump_image(directory / "original.png", frames[sample])
    dump_image(directory / "degrade.png", degraded[sample])
    dump_image(directory / "annotation.png", truth[sample].astype(np.uint8) * 255)
    for name, (filtered, mask) in variants.items():
        dump_image(directory / f"{name}_filtre.png", filtered)
        dump_image(directory / f"{name}_masque.png", mask.astype(np.uint8) * 255)
        dump_image(directory / f"{name}_superposition.png", overlay(filtered, mask))
    columns = len(variants)
    fig, axes = plt.subplots(2, columns, figsize=(3.45 * columns, 4.4), squeeze=False, layout="constrained")
    for j, (name, (filtered, mask)) in enumerate(variants.items()):
        axes[0, j].imshow(cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB))
        axes[0, j].set_title(NAMES[name])
        axes[1, j].imshow(cv2.cvtColor(overlay(filtered, mask), cv2.COLOR_BGR2RGB))
        for ax in axes[:, j]:
            ax.axis("off")
    fig.savefig(directory / "comparaison.png", dpi=135)
    plt.close(fig)


def evaluate(args):
    if args.frames < 2 or (args.sequences is not None and args.sequences < 1):
        raise ValueError("Choisir au moins deux images et une séquence.")
    # Conserver les partitions historiques du projet, même si le bruit change.
    names = partitions(args.davis, 68)[args.split][:args.sequences]
    if not names:
        raise ValueError("Partition DAVIS vide.")
    conditions = tuple(dict.fromkeys(args.conditions))
    methods = tuple(dict.fromkeys(("none", *args.methods)))
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError(f"Le dossier {args.out} contient déjà des résultats. Choisir un autre --out.")
    cv2.setNumThreads(1)
    device = runtime()
    protocol = {
        "status": "running", "split": args.split, "sequences": names,
        "frames_per_sequence": args.frames, "seed": args.seed, "partition_seed": 68,
        "device": str(device), "checkpoint": "sam2.1_hiera_small.pt",
        "conditions": {k: DEGRADATION_SETTINGS[k] for k in conditions},
        "filters": {k: FILTER_SETTINGS[k] for k in methods},
        "click": "unique clic positif, position intérieure de la plus grande instance à la première image",
        "aggregation": "moyenne par séquence, puis moyenne des séquences avec poids égaux",
        "temporal_mask_error": "variation absolue de l'erreur de masque signée après alignement par flot Farneback calculé sur les images originales, divisée par 2 ; région commune de référence (union des silhouettes annotées courante et précédente alignée, hors pixels invalides)",
        "jpeg_quality": 95,
    }
    write(args.out / "protocole.json", protocol)
    segmenter = Segmenter(device)
    rows = []
    timings = []
    total = len(names) * len(conditions) * len(methods)
    completed = 0
    print(f"{args.split} : {len(names)} séquences, {total} suivis SAM sur {device}", flush=True)
    for name in names:
        paths, frames, truth, valid, obj, point = load_clip(args.davis, name, args.frames)
        regions = temporal_regions(frames, truth, valid)
        sample = args.frames // 2
        for condition in conditions:
            rng = stable_seed(name, condition, args.seed)
            degraded = [degrade(frame, condition, rng) for frame in frames]
            variants = {}
            for method in methods:
                filtered, durations = [], []
                started = time.perf_counter()
                for frame in degraded:
                    t = time.perf_counter()
                    filtered.append(preprocess(frame, method))
                    durations.append(1000 * (time.perf_counter() - t))
                with tempfile.TemporaryDirectory(prefix="visionerase-preprocessing-") as folder:
                    temp = Path(folder)
                    work, masks = temp / "work", temp / "masks"
                    work.mkdir()
                    masks.mkdir()
                    for i, frame in enumerate(filtered):
                        dump_image(pic(work, i, "jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    initial = segmenter.click(pic(work, 0, "jpg"), [(*point, 1)])
                    save_mask(temp, 0, initial)
                    segmenter.propagate(work, {0: pic(temp, 0)}, masks, len(frames), lambda *_: None)
                    predictions = [image(pic(masks, i), True) > 0 for i in range(len(frames))]
                    if name == names[0]:
                        variants[method] = (image(pic(work, sample, "jpg")), predictions[sample])
                for i, pred in enumerate(predictions):
                    rows.append(dict(
                        sequence=name, frame=i, source_frame=paths[i].stem,
                        instance=obj, condition=condition, method=method,
                        **segmentation(pred, truth[i], valid[i]),
                        temporal_mask_error=temporal_mask_error(
                            pred, predictions[i - 1], truth[i], truth[i - 1], regions[i]
                        ) if i else None,
                        filter_ms=durations[i],
                    ))
                elapsed = time.perf_counter() - started
                timings.append(dict(sequence=name, condition=condition, method=method, seconds=elapsed))
                completed += 1
                print(f"[{completed}/{total}] {name} / {condition} / {method} : "
                      f"IoU {mean_score(rows[-len(frames):], 'iou'):.4f} | {elapsed:.2f} s", flush=True)
                save_csv(args.out / "par_image.csv", rows)
                save_csv(args.out / "temps.csv", timings)
            if name == names[0]:
                save_example(args.out / "exemples" / condition, sample, frames, degraded, truth, variants)
    per_sequence = aggregate(rows)
    summary = summarize(per_sequence, conditions, methods, args.seed)
    save_csv(args.out / "par_sequence.csv", per_sequence)
    save_csv(args.out / "comparaison.csv", summary)
    write(args.out / "comparaison.json", summary)
    label = "Validation interne" if args.split == "val" else "Test interne DAVIS"
    caption = f"{label} – {len(names)} séquence(s), {args.frames} images par séquence"
    save_plot(summary, conditions, methods, args.out / "iou.png", caption=caption)
    save_plot(summary, conditions, methods, args.out / "erreur_temporelle.png",
              metric="temporal_mask_error", caption=caption)
    protocol["status"] = "complete"
    protocol["evaluations"] = completed
    write(args.out / "protocole.json", protocol)
    print(f"Résultats : {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--davis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--sequences", type=int, help="Limiter les séquences pour un essai rapide.")
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--seed", type=int, default=68, help="Graine des dégradations et des intervalles de confiance.")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--methods", nargs="+", choices=FILTERS, default=FILTERS)
    evaluate(parser.parse_args())
