"""Spatial morphology and motion-compensated temporal regularisation, in work-image pixels."""

import cv2
import numpy as np


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def morph(mask, radius):
    u = mask.astype(np.uint8)
    if radius < 0:
        return cv2.erode(u, disk(-radius)).astype(bool)
    return cv2.dilate(u, disk(radius)).astype(bool)


def backward_flow(now, prev):
    g0 = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def warp(prev, flow, nearest=False):
    y, x = np.indices(flow.shape[:2], dtype=np.float32)
    return cv2.remap(
        prev,
        x + flow[..., 0],
        y + flow[..., 1],
        cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )


def iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0


def process(
    frame,
    mask,
    previous,
    method="adaptive",
    fixed=3,
    max_radius=5,
    protect=None,
    erosion=0,
):
    """previous=(previous BGR, previous raw mask, previous stabilised mask), or None."""
    raw = morph(mask, -erosion) if erosion else mask.astype(bool)
    radius = 0
    speed = instability = blur = 0.0
    stable = raw.copy()
    if method == "fixed":
        radius = fixed
    elif method == "adaptive" and raw.any():
        band = morph(raw, 2) ^ morph(raw, -2)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grad = cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
        blur = float(1 / (1 + np.median(grad[band]) / 64)) if band.any() else 0.0
        if previous is not None:
            old, old_raw, old_stable = previous
            flow = backward_flow(frame, old)
            align = warp(old, flow)
            error = np.mean(np.abs(align.astype(np.float32) - frame), axis=2)
            if np.median(error) < 38:  # discard history across scene cuts
                past = warp(old_raw.astype(np.uint8), flow, True) > 0
                speed = float(np.median(np.linalg.norm(flow[raw], axis=1)))
                instability = 1 - iou(raw, past)
                old_binary = warp(old_stable.astype(np.uint8), flow, True) > 0
                # Only near a current boundary with consistent photometry.
                stable |= old_binary & morph(raw, 1) & (error < 16)
        radius = min(
            max_radius,
            round(0.5 + 2 * min(speed / 12, 1) + 1.5 * blur + 2 * instability),
        )
    elif method not in ("raw", "adaptive"):
        raise ValueError("Méthode de masque inconnue")
    output = morph(stable, radius)
    if protect is not None:
        stable &= ~protect
        output &= ~protect
    return (
        output,
        stable,
        dict(radius=int(radius), speed=speed, instability=instability, blur=blur),
    )
