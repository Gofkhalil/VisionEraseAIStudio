"""Single-target SAM 2.1. Propagate away from the nearest reviewed keyframe."""

from contextlib import nullcontext
import shutil
import tempfile
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from backend.common import ASSETS, CFG, pic
from models.runtime import upstream
from processing.media import image, dump_image
from processing.preprocessing import preprocess

CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"


class Segmenter:
    def __init__(self, device, preprocessing="none"):
        upstream("sam")
        from sam2.build_sam import build_sam2_video_predictor

        self.device = device
        self.preprocessing = preprocessing
        self.model = build_sam2_video_predictor(
            CONFIG,
            str(ASSETS / "sam2.1_hiera_small.pt"),
            device=device,
            apply_postprocessing=False,
        )

    def _infer(self, paths, seed=None, points=None):
        """A bounded directory also works for reverse propagation, in reversed order."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            torch.inference_mode(),
            (
                sdpa_kernel(SDPBackend.MATH)
                if self.device.type == "cuda"
                else nullcontext()
            ),
            torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ),
        ):
            for j, src in enumerate(paths):
                path = pic(tmp, j, "jpg")
                if self.preprocessing == "none":
                    shutil.copyfile(src, path)
                else:
                    dump_image(path, preprocess(image(src), self.preprocessing))
            state = self.model.init_state(
                tmp, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            try:
                if points is not None:
                    _, _, logits = self.model.add_new_points_or_box(
                        state,
                        frame_idx=0,
                        obj_id=1,
                        points=np.float32([[p[0], p[1]] for p in points]),
                        labels=np.int32([p[2] for p in points]),
                    )
                    yield (logits[0, 0] > 0).cpu().numpy()
                else:
                    self.model.add_new_mask(state, 0, 1, seed)
                    for _, _, logits in self.model.propagate_in_video(
                        state, start_frame_idx=0
                    ):
                        yield (logits[0, 0] > 0).cpu().numpy()
            finally:
                self.model.reset_state(state)

    def click(self, frame, points, contour="auto"):
        """Automatic video decoder, or an explicitly selected point-consistent multimask extent."""
        if contour == "auto":
            return list(self._infer([frame], points=points))[0]
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        predictor = SAM2ImagePredictor(self.model, max_hole_area=0, max_sprinkle_area=0)
        xy = np.array([p[:2] for p in points], np.float32)
        labels = np.array([p[2] for p in points], np.int32)
        import cv2

        with (
            torch.inference_mode(),
            (
                sdpa_kernel(SDPBackend.MATH)
                if self.device.type == "cuda"
                else nullcontext()
            ),
            torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ),
        ):
            bgr = image(frame)
            if self.preprocessing != "none":
                bgr = preprocess(bgr, self.preprocessing)
            predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            masks, _, _ = predictor.predict(
                point_coords=xy, point_labels=labels, multimask_output=True
            )
        eligible = [
            m.astype(bool)
            for m in masks
            if all(bool(m[y, x]) == bool(label) for x, y, label in points)
        ]
        if not eligible:
            raise ValueError(
                "Aucun contour alternatif ne respecte tous les clics. Déplacer un point ou utiliser le pinceau."
            )
        eligible.sort(key=np.count_nonzero)
        return eligible[-1] if contour == "large" else eligible[0]

    def propagate(self, work, anchors, dest, n, progress):
        keys = sorted(anchors)
        finished = 0
        for pos, key in enumerate(keys):
            seed = image(anchors[key], True) > 0
            save_mask(dest, key, seed)
            finished += 1
            progress(finished, n, "Propagation SAM 2.1")
            lo = 0 if pos == 0 else (keys[pos - 1] + key) // 2 + 1
            hi = n - 1 if pos + 1 == len(keys) else (key + keys[pos + 1]) // 2
            for bound, step in [(lo, -1), (hi, 1)]:
                start, current = key, seed
                while start != bound:
                    count = min(abs(bound - start), CFG["sam_window"] - 1)
                    ids = [start + step * j for j in range(count + 1)]
                    for j, mask in enumerate(
                        self._infer([pic(work, i, "jpg") for i in ids], seed=current)
                    ):
                        if j:
                            save_mask(dest, ids[j], mask)
                            current = mask
                            finished += 1
                            progress(finished, n, "Propagation SAM 2.1")
                    start = ids[-1]


def save_mask(folder, i, mask):
    dump_image(pic(folder, i), mask.astype("uint8") * 255)
