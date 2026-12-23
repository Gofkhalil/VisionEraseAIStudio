"""Copy a user-selected clean background into an approved mask on a near-static shot."""
from contextlib import closing
import cv2
import numpy as np
from backend.common import pic
from processing.media import image, dump_image


class ReferencePlate:
    def __init__(self, ref, work_size):
        self.ref = ref
        self.size = work_size
        small = cv2.resize(ref, work_size, interpolation=cv2.INTER_AREA)
        self.gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.points = cv2.goodFeaturesToTrack(self.gray, 500, 0.006, 6)

    def registration(self, current, mask):
        gray = cv2.cvtColor(cv2.resize(current, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        message = "Fond de référence incompatible avec cette image. Choisir un fond dégagé dans le même plan, ou ProPainter."
        if self.points is None or len(self.points) < 8:
            raise ValueError(message)
        tracked, valid, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None)
        if tracked is None:
            raise ValueError(message)
        back, ok, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, tracked, None)
        if back is None:
            raise ValueError(message)
        xy = tracked.reshape(-1, 2)
        w, h = self.size
        x = np.clip(np.rint(xy[:, 0]).astype(int), 0, w-1)
        y = np.clip(np.rint(xy[:, 1]).astype(int), 0, h-1)
        good = (valid.ravel() != 0) & (ok.ravel() != 0) & (~mask[y, x])
        good &= (np.linalg.norm(back-self.points, axis=2).ravel() < 1.)
        points = self.points[good]
        if len(points) < 8:
            raise ValueError(message)
        matrix, inliers = cv2.estimateAffinePartial2D(points, tracked[good], method=cv2.RANSAC, ransacReprojThreshold=1.25)
        if matrix is None or inliers.sum() < max(8, 0.55*len(points)):
            raise ValueError(message)
        aligned = cv2.warpAffine(self.gray, matrix, self.size)
        available = cv2.warpAffine(np.ones_like(self.gray), matrix, self.size, flags=cv2.INTER_NEAREST).astype(bool)
        known = available & ~mask
        if known.sum() < 32:
            raise ValueError(message)
        delta = gray.astype(np.int16) - aligned.astype(np.int16)
        offset = float(np.median(delta[known]))
        if abs(offset) > 20 or np.median(np.abs(delta[known]-offset)) > 12:
            raise ValueError(message)
        # Allow subpixel edge motion; a black border or an occluded donor is never copied.
        safe_source = np.ones((h + 4, w + 4), dtype=np.uint8)
        padded_matrix = matrix.copy()
        padded_matrix[:, 2] -= matrix[:, :2] @ [2., 2.]
        safe = cv2.warpAffine(safe_source, padded_matrix, self.size, flags=cv2.INTER_NEAREST).astype(bool)
        if np.any(mask & ~safe):
            raise ValueError("Une partie du masque n’a pas de fond visible sur l’image de référence. Choisir une autre image dégagée ou ProPainter.")
        return matrix, offset

    def fill(self, current, mask):
        """Blend inside the mask only, using the native donor resolution."""
        mask = mask.astype(bool)
        if not mask.any():
            return current
        matrix, offset = self.registration(current, mask)
        h, w = current.shape[:2]
        sx, sy = w/self.size[0], h/self.size[1]
        scale = np.array([[sx,0,(sx-1)/2], [0,sy,(sy-1)/2], [0,0,1.]])
        native = (scale @ np.vstack([matrix, [0,0,1]]) @ np.linalg.inv(scale))[:2]
        small = mask.astype(np.uint8)
        x, y, rw, rh = cv2.boundingRect(small)
        x0, y0 = max(0, int(x*sx)-2), max(0, int(y*sy)-2)
        x1, y1 = min(w, int(np.ceil((x+rw)*sx))+2), min(h, int(np.ceil((y+rh)*sy))+2)
        native[:,2] -= [x0, y0]
        patch = cv2.warpAffine(self.ref, native, (x1-x0,y1-y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if offset:
            patch = cv2.add(patch, (offset,offset,offset,0))
        support = cv2.resize(small, (w,h), interpolation=cv2.INTER_NEAREST)[y0:y1,x0:x1]
        alpha = np.minimum(cv2.distanceTransform(support, cv2.DIST_L2, 3)/max(1.,1.5*sx), 1.)[:,:,None]
        roi = current[y0:y1,x0:x1]
        result = current.copy()
        result[y0:y1,x0:x1] = np.rint(roi + alpha*(patch.astype(np.float32)-roi)).astype(np.uint8)
        return result


def restore_reference(media, masks, out, meta, native, reference, progress):
    from processing.restore import original_frames

    size = meta["work_width"], meta["work_height"]
    cached = (media / "full").is_dir()
    source = media.parent / "original.mp4"

    def frames():
        if cached:
            for i in range(meta["count"]):
                yield image(pic(media / "full", i))
        else:
            yield from original_frames(source, meta)

    if not 0 <= reference < meta["count"]:
        raise ValueError("Numéro de l’image de fond hors vidéo.")
    progress(0, 0, "Lecture de l’image de fond")
    if cached:
        donor = image(pic(media / "full", reference))
    else:
        with closing(frames()) as reader:
            for i, frame in enumerate(reader):
                if i == reference:
                    donor = frame
                    break
    if not native:
        donor = cv2.resize(donor, size, interpolation=cv2.INTER_AREA)
    # The user explicitly selects a frame that shows the whole background without its subject.
    plate = ReferencePlate(donor, size)
    with closing(frames()) as reader:
        for i, frame in enumerate(reader):
            if not native:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            try:
                rendered = frame if i == reference else plate.fill(frame, image(pic(masks,i),True)>0)
            except ValueError as exc:
                raise ValueError(f"Image {i+1} : {exc}") from exc
            dump_image(pic(out, i), rendered, [cv2.IMWRITE_PNG_COMPRESSION,1])
            progress(i+1, meta["count"], "Reconstruction avec le fond de référence")
