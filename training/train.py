"""Supervised DAVIS refinement with fixed sequence partitions, paired baselines and early stopping."""

import argparse
import csv
import random
from pathlib import Path
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from backend.common import write
from evaluation.metrics import segmentation
from evaluation.paired import bootstrap_delta
from models.runtime import runtime
from processing.masks import morph
from training.refiner import Refiner, inputs


def partitions(root, seed):
    p = root / "ImageSets/2017"
    train = sorted((p / "train.txt").read_text().split())
    test = sorted((p / "val.txt").read_text().split())
    rng = random.Random(seed)
    rng.shuffle(train)
    k = max(1, len(train) // 5)
    parts = dict(train=sorted(train[k:]), val=sorted(train[:k]), test=test)
    if any(
        set(parts[a]) & set(parts[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("Fuite entre partitions.")
    return parts


class Davis(Dataset):
    def __init__(self, root, seqs, split, size, limit, seed):
        self.items = []
        self.split = split
        self.size = size
        self.seed = seed
        self.epoch = 0
        for seq in seqs:
            labels = sorted((root / "Annotations/480p" / seq).glob("*.png"))
            if not labels:
                raise FileNotFoundError(seq)
            for i in np.linspace(
                0, len(labels) - 1, min(limit, len(labels)), dtype=int
            ):
                p = labels[i]
                self.items.append(
                    (root / "JPEGImages/480p" / seq / (p.stem + ".jpg"), p, seq)
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp, seq = self.items[i]
        rng = np.random.default_rng(self.seed + i + 100003 * self.epoch)
        a = cv2.cvtColor(np.asarray(Image.open(ip).convert("RGB")), cv2.COLOR_RGB2BGR)
        lbl = np.array(Image.open(mp))
        ids = np.unique(lbl)
        ids = ids[(ids > 0) & (ids < 255)]
        target = lbl == (rng.choice(ids) if len(ids) else -1)
        # Letterbox preserves object aspect ratio and excludes void/padded pixels from losses.
        h, w = target.shape
        W, H = self.size
        s = min(W / w, H / h)
        wh = (max(1, round(w * s)), max(1, round(h * s)))

        def resize(x, nearest):
            z = cv2.resize(
                x, wh, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
            )
            return cv2.copyMakeBorder(
                z, 0, H - wh[1], 0, W - wh[0], cv2.BORDER_CONSTANT
            )

        a = resize(a, False)
        t = resize(target.astype(np.uint8), True) > 0
        valid = resize((lbl != 255).astype(np.uint8), True) > 0
        if self.split == "train" and rng.random() < 0.5:
            a, t, valid = a[:, ::-1].copy(), t[:, ::-1].copy(), valid[:, ::-1].copy()
        if self.split == "train":
            a = np.clip(
                a.astype(float) * rng.uniform(0.85, 1.15) + rng.uniform(-8, 8), 0, 255
            ).astype(np.uint8)
        r = int(rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4]))
        coarse = morph(t, r)
        dx, dy = rng.integers(-2, 3, size=2)
        coarse = (
            cv2.warpAffine(
                coarse.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H)
            )
            > 0
        )
        return (
            inputs(a, coarse),
            torch.from_numpy(t[None].copy()).float(),
            torch.from_numpy(valid[None].copy()),
            seq,
        )


def run_epoch(model, loader, dev, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    rows = []
    for x, t, valid, seq in loader:
        x, t, valid = x.to(dev), t.to(dev), valid.to(dev)
        with (
            torch.set_grad_enabled(training),
            torch.autocast(dev.type, enabled=dev.type == "cuda", dtype=torch.float16),
        ):
            z = model(x)
            p = z.float().sigmoid()
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                z, t, reduction="none"
            )
            d = (2 * (p * t * valid).sum((1, 2, 3)) + 1) / (
                ((p + t) * valid).sum((1, 2, 3)) + 1
            )
            loss = (bce * valid).sum() / valid.sum().clamp_min(1) + 1 - d.mean()
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        for j, name in enumerate(seq):
            base = x[j, 3].detach().cpu().numpy() > 0.5
            final = (z[j, 0].detach().cpu().numpy() > 0) & morph(base, 6) | morph(
                base, -6
            )
            true = t[j, 0].cpu().numpy() > 0.5
            v = valid[j, 0].cpu().numpy()
            row = dict(sequence=name, loss=float(loss.detach()))
            for prefix, mask in (("base", base), ("refined", final)):
                row.update(
                    {
                        prefix + "_" + k: value
                        for k, value in segmentation(mask, true, v).items()
                    }
                )
            rows.append(row)
    return rows


def mean(rows, k):
    return float(np.mean([r[k] for r in rows]))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/training"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--per-sequence", type=int, default=16)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=68)
    a = ap.parse_args()
    if (
        min(a.epochs, a.patience, a.batch, a.per_sequence) < 1
        or not 32 <= a.width <= 960
    ):
        ap.error("Paramètres positifs et largeur comprise entre 32 et 960 requis.")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    cv2.setNumThreads(1)
    dev = runtime()
    parts = partitions(a.davis, a.seed)
    write(a.out / "splits.json", parts)
    sets = {
        k: Davis(
            a.davis, seq, k, (a.width, round(a.width * 0.6)), a.per_sequence, a.seed
        )
        for k, seq in parts.items()
    }
    loaders = {
        k: DataLoader(s, batch_size=a.batch, shuffle=k == "train", num_workers=0)
        for k, s in sets.items()
    }
    model = Refiner().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=2, factor=0.5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    best = -1
    wait = 0
    history = []
    for epoch in range(a.epochs):
        sets["train"].epoch = epoch
        tr = run_epoch(model, loaders["train"], dev, opt, scaler)
        va = run_epoch(model, loaders["val"], dev)
        score = mean(va, "refined_iou")
        history.append(
            dict(
                epoch=epoch + 1,
                train_loss=mean(tr, "loss"),
                val_loss=mean(va, "loss"),
                train_iou=mean(tr, "refined_iou"),
                val_iou=score,
                val_base=mean(va, "base_iou"),
                lr=opt.param_groups[0]["lr"],
            )
        )
        print(history[-1], flush=True)
        save_csv(a.out / "history.csv", history)
        scheduler.step(score)
        if score > best:
            best = score
            wait = 0
            temp = a.out / "best.tmp"
            torch.save(model.state_dict(), temp)
            temp.replace(a.out / "best.pt")
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(
        torch.load(a.out / "best.pt", map_location=dev, weights_only=True)
    )
    test = run_epoch(model, loaders["test"], dev)
    save_csv(a.out / "paired_test.csv", test)
    write(a.out / "paired_uncertainty.json", bootstrap_delta(test, a.seed))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for key in ("train_loss", "val_loss"):
        ax[0].plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
    for key in ("val_iou", "val_base"):
        ax[1].plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
    for panel in ax:
        panel.set_xlabel("Époque")
        panel.legend()
        panel.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(a.out / "courbes.png", dpi=140)
    plt.close(fig)
    write(
        a.out / "summary.json",
        dict(
            device=str(dev),
            samples={k: len(s) for k, s in sets.items()},
            parameters=sum(p.numel() for p in model.parameters()),
            best_val=best,
            settings=vars(a) | {"davis": a.davis.name, "out": a.out.name},
            test={k: mean(test, k) for k in test[0] if k not in ("sequence", "loss")},
        ),
    )


if __name__ == "__main__":
    main()
