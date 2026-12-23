"""Bounded-context adapter for the official RAFT + flow completion + ProPainter weights."""

import cv2
import numpy as np
import torch
from backend.common import ASSETS
from models.runtime import upstream


class Painter:
    def __init__(self, device, decoder_path=None):
        upstream("pro")
        from model.modules.flow_comp_raft import RAFT_bi
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet
        from model.propainter import InpaintGenerator

        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.raft = RAFT_bi(str(ASSETS / "raft-things.pth"), device).eval()
        self.flow = (
            RecurrentFlowCompleteNet(str(ASSETS / "recurrent_flow_completion.pth"))
            .to(device, self.dtype)
            .eval()
        )
        self.net = (
            InpaintGenerator(model_path=str(ASSETS / "ProPainter.pth"))
            .to(device, self.dtype)
            .eval()
        )
        if decoder_path is not None:
            weights = torch.load(decoder_path, map_location="cpu", weights_only=True)
            self.net.decoder.load_state_dict(weights, strict=True)

    @torch.inference_mode()
    def predict(self, frames, masks, profile, progress=None):
        """Return BGR predictions. Only the caller composites into the original."""
        original_count = len(frames)
        if original_count == 1:
            frames, masks = frames * 2, masks * 2

        def report(completed, label):
            if progress is not None:
                if self.device.type == "cuda":
                    torch.cuda.current_stream().synchronize()
                progress(completed, len(frames) + 2, label)

        report(0, "Estimation RAFT")
        h, w = frames[0].shape[:2]
        scale = min(
            1.0,
            profile["long_edge"] / max(h, w),
            (profile["pixel_budget"] / (h * w)) ** 0.5,
        )
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        # RAFT's four-level correlation pyramid needs both dimensions >=128 for stable normalization.
        pw, ph = max(128, (sw + 7) // 8 * 8), max(128, (sh + 7) // 8 * 8)

        def prepare(a, binary):
            im = cv2.resize(
                a,
                (sw, sh),
                interpolation=cv2.INTER_NEAREST if binary else cv2.INTER_AREA,
            )
            return cv2.copyMakeBorder(im, 0, ph - sh, 0, pw - sw, cv2.BORDER_REPLICATE)

        rgb = np.stack([prepare(x, False)[:, :, ::-1] for x in frames])
        fg = np.stack([prepare(x.astype(np.uint8), True) for x in masks])
        video = (
            torch.from_numpy(rgb)
            .to(self.device, torch.float32)
            .permute(0, 3, 1, 2)[None]
            / 127.5
            - 1
        )
        mask = torch.from_numpy(fg).to(self.device, self.dtype)[None, :, None]
        # Pairwise RAFT prevents the quadratic all-pairs cost from being multiplied by window length.
        forward, backward = [], []
        for i in range(len(frames) - 1):
            f, b = self.raft(video[:, i : i + 2], iters=profile["raft_iters"])
            forward.append(f.to(self.dtype))
            backward.append(b.to(self.dtype))
            report(i + 1, "Estimation RAFT")
        flows = (torch.cat(forward, 1), torch.cat(backward, 1))
        completed, _ = self.flow.forward_bidirect_flow(flows, mask)
        completed = self.flow.combine_flow(flows, completed, mask)
        report(len(frames), "Flux complété")
        video = video.to(self.dtype)
        warped, holes = self.net.img_propagation(
            video * (1 - mask), completed, mask, "nearest"
        )
        filled = video * (1 - mask) + warped.reshape_as(video) * mask
        report(len(frames) + 1, "Propagation terminée · synthèse en cours")
        updated_masks = holes.reshape_as(mask)
        # Limit the temporal self-attention matrix independently of the optical-flow window.
        # Each core has contiguous motion links and up to two distant reference frames.
        length = len(frames)
        tile = length if length <= 8 else 4
        outputs = []
        for start in range(0, length, tile):
            stop = min(length, start + tile)
            lo = max(0, start - 1)
            hi = min(length, stop + 1)
            neighbors = list(range(lo, hi))
            references = [i for i in (0, length - 1) if i not in neighbors]
            ids = neighbors + references
            local_flows = tuple(f[:, lo : hi - 1].contiguous() for f in completed)
            pred = self.net(
                filled[:, ids],
                local_flows,
                mask[:, ids],
                updated_masks[:, ids],
                len(neighbors),
            )
            arr = (
                ((pred[0, start - lo : stop - lo].float() + 1) * 127.5)
                .clamp(0, 255)
                .byte()
                .cpu()
                .permute(0, 2, 3, 1)
                .numpy()
            )
            for x in arr:
                outputs.append(
                    cv2.resize(x[:sh, :sw, ::-1], (w, h), interpolation=cv2.INTER_CUBIC)
                )
        report(length + 2, "Synthèse terminée")
        return outputs[:original_count]
