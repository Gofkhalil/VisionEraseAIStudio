"""Fine-tune only ProPainter's decoder on simulated DAVIS video occlusions."""

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from backend.common import ROOT, write
from evaluation.metrics import reconstruction, temporal
from evaluation.paired import bootstrap_delta
from models.inpaint import Painter
from models.runtime import runtime
from processing.masks import backward_flow
from processing.media import image
from training.train import partitions, save_csv


class DavisClips:
    """A clean clip and a moving, textured object cut from the same data partition."""

    def __init__(self, root, names, width, height, frames, seed, per_sequence):
        self.root = root
        self.names = names
        self.width, self.height = width, height
        self.frames = frames
        self.seed = seed
        self.per_sequence = per_sequence
        self.images = {
            name: sorted((root / "JPEGImages/480p" / name).glob("*.jpg"))
            for name in names
        }
        self.labels = {
            name: sorted((root / "Annotations/480p" / name).glob("*.png"))
            for name in names
        }
        if len(names) < 2 or any(
            len(self.images[n]) < frames or not self.labels[n] for n in names
        ):
            raise ValueError(
                "Chaque partition doit contenir au moins deux séquences annotées assez longues."
            )

    def sample(self, name, index, epoch):
        rng = np.random.default_rng(
            self.seed + self.names.index(name) * 10007 + index * 101 + epoch * 1000003
        )
        files = self.images[name]
        start = int(rng.integers(0, len(files) - self.frames + 1))
        frames = [
            cv2.resize(
                image(p), (self.width, self.height), interpolation=cv2.INTER_AREA
            )
            for p in files[start : start + self.frames]
        ]
        donor_names = [n for n in self.names if n != name]
        for _ in range(20):
            donor_name = rng.choice(donor_names)
            label = self.labels[donor_name][
                int(rng.integers(len(self.labels[donor_name])))
            ]
            ids = np.array(Image.open(label))
            values, counts = np.unique(ids, return_counts=True)
            instances = values[(values > 0) & (values < 255) & (counts >= 100)]
            if len(instances):
                break
        else:
            raise RuntimeError("Impossible de trouver un objet donneur annoté.")
        silhouette = ids == rng.choice(instances)
        x, y, w, h = cv2.boundingRect(silhouette.astype(np.uint8))
        donor = image(
            self.root / "JPEGImages/480p" / donor_name / (label.stem + ".jpg")
        )
        donor = donor[y : y + h, x : x + w]
        silhouette = silhouette[y : y + h, x : x + w]
        # Vary the relative object size without distorting its shape.
        desired = rng.uniform(0.035, 0.18) * self.width * self.height
        scale = min(
            np.sqrt(desired / silhouette.sum()),
            0.7 * self.width / w,
            0.85 * self.height / h,
        )
        ow, oh = max(2, round(w * scale)), max(2, round(h * scale))
        donor = cv2.resize(donor, (ow, oh), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(
            silhouette.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR
        ).clip(0, 1)
        ox = rng.uniform(0, self.width - ow)
        oy = rng.uniform(0, self.height - oh)
        dx, dy = (
            rng.uniform(-0.035, 0.035) * self.width,
            rng.uniform(-0.025, 0.025) * self.height,
        )
        observed, masks = [], []
        for i, clean in enumerate(frames):
            px = int(np.clip(round(ox + i * dx), 0, self.width - ow))
            py = int(np.clip(round(oy + i * dy), 0, self.height - oh))
            obs = clean.copy()
            region = obs[py : py + oh, px : px + ow]
            region[:] = np.rint(
                region * (1 - alpha[..., None]) + donor * alpha[..., None]
            ).astype(np.uint8)
            raw = np.zeros((self.height, self.width), np.uint8)
            raw[py : py + oh, px : px + ow] = alpha > 0
            mask = (
                cv2.dilate(raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                > 0
            )
            observed.append(obs)
            masks.append(mask)
        return frames, observed, masks, start

    def clips(self, epoch=0, shuffle=False):
        choices = [(name, i) for name in self.names for i in range(self.per_sequence)]
        if shuffle:
            np.random.default_rng(self.seed + epoch).shuffle(choices)
        for name, i in choices:
            yield name, i, self.sample(name, i, epoch)


def features(painter, observed, masks, profile):
    """Get the exact frozen decoder input from the production inference path."""
    captured = []
    hook = painter.net.decoder.register_forward_pre_hook(
        lambda _net, inputs: captured.append(inputs[0])
    )
    try:
        baseline = painter.predict(observed, masks, profile)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Le fine-tuning attend une fenêtre de 2 à 8 images.")
    # The inference tensor must be copied outside inference_mode before backpropagation.
    return captured[0].detach().clone(), baseline


def decoder_output(decoder, latent, device):
    with torch.autocast(
        device.type, enabled=device.type == "cuda", dtype=torch.float16
    ):
        return decoder(latent).tanh().float()


def targets(clean, masks, device):
    rgb = np.stack([frame[:, :, ::-1] for frame in clean])
    target = (
        torch.from_numpy(rgb.copy()).to(device, torch.float32).permute(0, 3, 1, 2)
        / 127.5
        - 1
    )
    mask = torch.from_numpy(np.stack(masks)).to(device, torch.float32)[:, None]
    return target, mask


def loss_for(pred, target, mask, clean):
    error = pred - target
    hole = (error.abs() * mask).sum() / (3 * mask.sum()).clamp_min(1)
    valid = (error.abs() * (1 - mask)).sum() / (3 * (1 - mask).sum()).clamp_min(1)
    h, w = mask.shape[-2:]
    y, x = np.indices((h, w), dtype=np.float32)
    grids = []
    for current, previous in zip(clean[1:], clean[:-1]):
        flow = backward_flow(current, previous)
        grids.append(
            np.stack(
                (
                    2 * (x + flow[..., 0]) / (w - 1) - 1,
                    2 * (y + flow[..., 1]) / (h - 1) - 1,
                ),
                axis=-1,
            )
        )
    grid = torch.from_numpy(np.stack(grids)).to(pred.device)
    inside = (grid.abs() <= 1).all(-1)[:, None] * mask[1:]
    composed_error = error * mask
    earlier = F.grid_sample(composed_error[:-1], grid, align_corners=True)
    consistency = ((composed_error[1:] - earlier).abs() * inside).sum() / (
        3 * inside.sum()
    ).clamp_min(1)
    return hole + 0.1 * valid + 0.15 * consistency


def as_bgr(pred):
    values = ((pred + 1) * 127.5).clamp(0, 255).byte().cpu().permute(0, 2, 3, 1).numpy()
    return [a[:, :, ::-1].copy() for a in values]


def measure(predictions, clean, masks):
    rows = []
    previous = None
    for pred, truth, mask in zip(predictions, clean, masks):
        composed = truth.copy()
        composed[mask] = pred[mask]
        row = reconstruction(composed, truth, mask)
        row["mae_roi"] = float(
            np.abs(composed[mask].astype(np.float32) - truth[mask]).mean() / 255
        )
        row["warp_error"] = (
            temporal(composed, previous[0], truth, previous[1], mask)
            if previous
            else None
        )
        rows.append(row)
        previous = composed, truth
    return {
        key: float(np.mean([row[key] for row in rows if row[key] is not None]))
        for key in ("psnr_roi_db", "ssim_roi", "mae_roi", "warp_error", "outside_mae")
    }


def average(rows, prefix):
    return {
        key: float(np.mean([r[prefix + key] for r in rows]))
        for key in ("psnr_roi_db", "ssim_roi", "mae_roi", "warp_error", "outside_mae")
    }


@torch.no_grad()
def evaluate(painter, decoder, data, profile, device, label):
    decoder.eval()
    results = []
    for name, i, (clean, observed, masks, start) in data.clips():
        latent, baseline = features(painter, observed, masks, profile)
        tuned = as_bgr(decoder_output(decoder, latent, device))
        row = dict(sequence=name, clip=i, first_frame=start)
        for label_prefix, result in (("base_", baseline), ("tuned_", tuned)):
            row.update(
                {label_prefix + k: v for k, v in measure(result, clean, masks).items()}
            )
        results.append(row)
        if len(results) % 6 == 0:
            print(
                f"{label}: {len(results)}/{len(data.names) * data.per_sequence} clips",
                flush=True,
            )
    return results


def train_epoch(painter, decoder, data, profile, device, epoch, optimizer, scaler):
    decoder.train()
    losses = []
    for name, _, (clean, observed, masks, _) in data.clips(epoch, shuffle=True):
        latent, _ = features(painter, observed, masks, profile)
        target, mask = targets(clean, masks, device)
        optimizer.zero_grad(set_to_none=True)
        pred = decoder_output(decoder, latent, device)
        loss = loss_for(pred, target, mask, clean)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Perte non finie sur {name}.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        if len(losses) % 8 == 0:
            print(
                f"Époque {epoch}: {len(losses)}/{len(data.names) * data.per_sequence}, perte {np.mean(losses):.5f}",
                flush=True,
            )
    return float(np.mean(losses))


def score(metrics):
    return metrics["mae_roi"] + 0.15 * metrics["warp_error"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--davis", type=Path, default=ROOT / "data/DAVIS")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs/propainter_finetune"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--clips-per-sequence", type=int, default=1)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--width", type=int, default=432)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--raft-iters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=68)
    parser.add_argument(
        "--limit-sequences",
        type=int,
        default=0,
        help="Petit essai technique; 0 utilise toutes les séquences.",
    )
    args = parser.parse_args()
    if (
        not 2 <= args.frames <= 8
        or min(args.width, args.height) < 128
        or args.width % 8
        or args.height % 8
    ):
        parser.error("2 à 8 images, dimensions multiples de 8 et au moins 128 px.")
    if (
        min(args.epochs, args.clips_per_sequence, args.raft_iters) < 1
        or args.lr <= 0
        or args.limit_sequences == 1
        or args.limit_sequences < 0
    ):
        parser.error(
            "Valeurs d'entraînement positives; limite de séquences 0 ou au moins 2."
        )
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(
            "Choisir un nouveau dossier --out pour conserver l'expérience précédente."
        )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    device = runtime()
    parts = partitions(args.davis, args.seed)
    if args.limit_sequences:
        parts = {k: names[: args.limit_sequences] for k, names in parts.items()}
    write(args.out / "splits.json", parts)
    sets = {
        k: DavisClips(
            args.davis,
            names,
            args.width,
            args.height,
            args.frames,
            args.seed + (0 if k == "train" else 100000 if k == "val" else 200000),
            args.clips_per_sequence if k == "train" else 1,
        )
        for k, names in parts.items()
    }
    profile = dict(
        long_edge=max(args.width, args.height),
        pixel_budget=args.width * args.height,
        raft_iters=args.raft_iters,
    )
    painter = Painter(device)
    painter.net.requires_grad_(False)
    decoder = copy.deepcopy(painter.net.decoder).float().to(device)
    decoder.requires_grad_(True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best = float("inf")
    best_epoch = None
    print(
        f"Appareil {device}; {sum(p.numel() for p in decoder.parameters()):,} paramètres du décodeur entraînables.",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(
            painter, decoder, sets["train"], profile, device, epoch, optimizer, scaler
        )
        rows = evaluate(painter, decoder, sets["val"], profile, device, "Validation")
        base, tuned = average(rows, "base_"), average(rows, "tuned_")
        value = score(tuned)
        record = dict(
            epoch=epoch,
            train_loss=loss,
            base_val_score=score(base),
            tuned_val_score=value,
            base_val_psnr=base["psnr_roi_db"],
            tuned_val_psnr=tuned["psnr_roi_db"],
            base_val_temporal=base["warp_error"],
            tuned_val_temporal=tuned["warp_error"],
        )
        history.append(record)
        print(record, flush=True)
        save_csv(args.out / "history.csv", history)
        if value < best:
            best, best_epoch = value, epoch
            tmp = args.out / "decoder.tmp"
            torch.save(
                {k: v.detach().cpu() for k, v in decoder.state_dict().items()}, tmp
            )
            tmp.replace(args.out / "best_decoder.pt")
            save_csv(args.out / "paired_validation.csv", rows)
    decoder.load_state_dict(
        torch.load(args.out / "best_decoder.pt", map_location=device, weights_only=True)
    )
    test = evaluate(painter, decoder, sets["test"], profile, device, "Test réservé")
    save_csv(args.out / "paired_test.csv", test)
    write(
        args.out / "paired_uncertainty.json",
        {
            key: bootstrap_delta(
                test, args.seed, before="base_" + key, after="tuned_" + key
            )
            for key in ("psnr_roi_db", "ssim_roi", "mae_roi", "warp_error")
        },
    )
    baseline, tuned = average(test, "base_"), average(test, "tuned_")
    summary = dict(
        device=str(device),
        trainable_parameters=sum(p.numel() for p in decoder.parameters()),
        settings=vars(args) | {"davis": str(args.davis), "out": str(args.out)},
        sequences={k: len(v) for k, v in parts.items()},
        best_epoch=best_epoch,
        baseline_test=baseline,
        tuned_test=tuned,
        validation_improved=history[best_epoch - 1]["tuned_val_score"]
        < history[best_epoch - 1]["base_val_score"],
        test_score_improved=score(tuned) < score(baseline),
        peak_vram_gib=torch.cuda.max_memory_reserved() / 2**30
        if device.type == "cuda"
        else None,
    )
    write(args.out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
