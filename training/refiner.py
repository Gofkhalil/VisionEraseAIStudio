"""Small residual encoder-decoder. Expose the same procedure at training and inference."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(c, n):
    return nn.Sequential(
        nn.Conv2d(c, n, 3, padding=1),
        nn.GroupNorm(4, n),
        nn.SiLU(),
        nn.Conv2d(n, n, 3, padding=1),
        nn.GroupNorm(4, n),
        nn.SiLU(),
    )


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = block(4, 12)
        self.context = block(12, 24)
        self.fuse = block(36, 12)
        self.head = nn.Conv2d(12, 1, 1)

    def forward(self, x):
        edge = self.stem(x)
        low = self.context(F.avg_pool2d(edge, 2))
        low = F.interpolate(
            low, size=edge.shape[-2:], mode="bilinear", align_corners=False
        )
        delta = self.head(self.fuse(torch.cat((edge, low), 1)))
        return delta + 2 * (2 * x[:, 3:4] - 1)


def inputs(bgr, mask):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return torch.from_numpy(
        np.dstack((rgb, mask.astype(np.float32))).transpose(2, 0, 1).copy()
    )


@torch.inference_mode()
def refine(model, device, bgr, mask):
    from processing.masks import morph

    logits = model(inputs(bgr, mask).unsqueeze(0).to(device))[0, 0]
    result = (logits > 0).cpu().numpy()
    return (result & morph(mask, 6)) | morph(mask, -6)
