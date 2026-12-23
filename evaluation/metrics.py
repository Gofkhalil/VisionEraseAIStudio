"""Region-aware segmentation and full-reference restoration metrics."""

import numpy as np
from skimage.metrics import structural_similarity


def segmentation(pred, truth, valid=None):
    p = np.asarray(pred, bool)
    t = np.asarray(truth, bool)
    if valid is not None:
        p, t = p[valid], t[valid]
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())

    def ratio(num, den):
        return num / den if den else 1.0

    return dict(
        iou=ratio(tp, tp + fp + fn),
        dice=ratio(2 * tp, 2 * tp + fp + fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
    )


def reconstruction(output, clean, roi):
    if not roi.any():
        raise ValueError("Zone de référence vide")
    delta = (output.astype(float) - clean) / 255.0
    mse = (delta[roi] ** 2).mean()
    _, local = structural_similarity(
        clean, output, data_range=255, channel_axis=2, full=True
    )
    outside = np.abs(delta[~roi]).mean() if (~roi).any() else 0.0
    return dict(
        psnr_roi_db=float(-10 * np.log10(mse)) if mse > 0 else None,
        exact_roi=bool(mse == 0),
        ssim_roi=float(local[roi].mean()),
        outside_mae=float(outside),
    )


def temporal(out, prev, ref, prevref, roi):
    from processing.masks import backward_flow, warp

    flow = backward_flow(ref, prevref)
    valid = (warp(np.ones(roi.shape, np.uint8), flow, True) > 0) & roi
    if not valid.any():
        return None
    err = out.astype(np.float32) - ref.astype(np.float32)
    older = prev.astype(np.float32) - prevref.astype(np.float32)
    return float(np.abs(err - warp(older, flow))[valid].mean() / 255.0)
