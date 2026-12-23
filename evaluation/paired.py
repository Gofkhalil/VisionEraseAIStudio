"""Resample independent video sequences, keeping paired measurements together."""

from collections import defaultdict
import numpy as np


def bootstrap_delta(rows, seed=68, *, before="base_iou", after="refined_iou"):
    grouped = defaultdict(list)
    for r in rows:
        if r[before] is not None and r[after] is not None:
            grouped[r["sequence"]].append(float(r[after]) - float(r[before]))
    if not grouped:
        raise ValueError("Aucune mesure appariée disponible.")
    per_sequence = {k: float(np.mean(v)) for k, v in sorted(grouped.items())}
    differences = np.asarray(list(per_sequence.values()))
    rng = np.random.default_rng(seed)
    estimates = rng.choice(differences, (5000, len(differences)), replace=True).mean(1)
    return dict(
        sequence_deltas=per_sequence,
        mean_delta=float(differences.mean()),
        percentile_95=np.quantile(estimates, [0.025, 0.975]).tolist(),
        resamples=5000,
        seed=seed,
    )
