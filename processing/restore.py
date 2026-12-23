"""Predict bounded windows, then restrict all changes to the approved support."""

from contextlib import ExitStack, closing

import av
import cv2
import numpy as np
from backend.common import CFG, pic
from processing.media import image, dump_image


def affine_background(source, target, sm, tm):
    """Estimate a background transform with foreground-excluded corners and RANSAC."""
    a = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(a, 150, 0.015, 5, mask=(~sm).astype(np.uint8) * 255)
    matrix = np.eye(2, 3, dtype=np.float32)
    if pts is not None and len(pts) >= 8:
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
        if q is not None:
            xy = np.int32(np.rint(q[:, 0]))
            valid = (
                (ok[:, 0] > 0)
                & (xy[:, 0] >= 0)
                & (xy[:, 0] < b.shape[1])
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < b.shape[0])
            )
            inds = np.flatnonzero(valid)
            inds = inds[~tm[xy[inds, 1], xy[inds, 0]]]
            if len(inds) >= 8:
                est, inlier = cv2.estimateAffinePartial2D(
                    pts[inds], q[inds], method=cv2.RANSAC, ransacReprojThreshold=2
                )
                if est is not None and inlier.sum() >= max(6, 0.5 * len(inds)):
                    matrix = est.astype(np.float32)
    size = (b.shape[1], b.shape[0])
    donor = cv2.warpAffine(source, matrix, size)
    valid = (
        cv2.warpAffine((~sm).astype(np.uint8), matrix, size, flags=cv2.INTER_NEAREST)
        > 0
    )
    known = valid & ~tm
    if (
        known.sum() < 20
        or np.median(np.abs(donor[known].astype(np.float32) - target[known])) > 18
    ):
        valid[:] = False
    return donor, valid


def neighbor_fill(frames, masks, i, span):
    src = frames[i]
    need = masks[i].copy()
    result = src.copy()
    for delta in range(1, span + 1):
        for j in (i - delta, i + delta):
            if 0 <= j < len(frames) and need.any():
                donor, valid = affine_background(frames[j], src, masks[j], masks[i])
                take = need & valid
                result[take] = donor[take]
                need[take] = False
    if need.any():
        result = cv2.inpaint(result, need.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return result


def original_frames(path, meta):
    """Read the same presentation frames, timestamps and orientation used at import."""
    with av.open(str(path)) as reader:
        stream = reader.streams[meta["video_stream_index"]]
        decoded = reader.decode(stream)
        for index, pts in enumerate(meta["pts"]):
            frame = next(decoded, None)
            if frame is None or frame.pts != pts:
                raise ValueError(f"Horodatage source différent à l’image {index + 1}.")
            bgr = np.ascontiguousarray(np.rot90(frame.to_ndarray(format="bgr24"), (frame.rotation // 90) % 4))
            if bgr.shape[:2] != (meta["height"], meta["width"]):
                raise ValueError(f"Dimensions source différentes à l’image {index + 1}.")
            yield bgr


def restore(media, masks, out, meta, mode, engine, native, progress, model=None):
    p = CFG[mode]
    n = meta["count"]
    full = media / "full"
    cached = full.is_dir()  # Existing sessions and benchmark fixtures.
    size = (meta["work_width"], meta["work_height"])
    with ExitStack() as stack:
        if not cached:
            source = media.parent / "original.mp4"
            working = stack.enter_context(closing(original_frames(source, meta)))
            if native:
                originals = stack.enter_context(closing(original_frames(source, meta)))
        window = {}
        next_work = 0
        for first in range(0, n, p["core"]):
            end = min(n, first + p["core"])
            lo = max(0, first - p["halo"])
            hi = min(n, end + p["halo"])
            window = {j: f for j, f in window.items() if j >= lo}
            while next_work < hi:
                frame = image(pic(full, next_work)) if cached else next(working)
                window[next_work] = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                next_work += 1
            frames = [window[j] for j in range(lo, hi)]
            binary = [image(pic(masks, j), True) > 0 for j in range(lo, hi)]
            predictions = None
            if engine == "propainter" and any(x.any() for x in binary):

                def window_progress(done, total, label):
                    progress(done, total, f"{label} · images {first + 1} à {end} sur {n}")

                predictions = model.predict(frames, binary, p, progress=window_progress)
            for j in range(first, end):
                k = j - lo
                if native:
                    src = image(pic(full, j)) if cached else next(originals)
                else:
                    src = frames[k].copy()
                w, h = src.shape[1], src.shape[0]
                support = (
                    cv2.resize(
                        binary[k].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                    )
                    > 0
                )
                if support.any():
                    repair = (
                        predictions[k]
                        if predictions is not None
                        else neighbor_fill(frames, binary, k, p["neighbors"])
                    )
                    src[support] = cv2.resize(
                        repair, (w, h), interpolation=cv2.INTER_CUBIC
                    )[support]
                dump_image(pic(out, j), src, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                progress(j + 1, n, "Reconstruction du fond")
