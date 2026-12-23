"""Verify binaries and exercise actual operators on the selected device."""

import argparse
import importlib.metadata as metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path
import torch
import torchvision
from torch.nn.attention import SDPBackend, sdpa_kernel
from backend.common import ROOT, write
from models.runtime import runtime
from scripts.install_models import install


def check(cpu=False, weights=True):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Python 3.12 requis.")
    if (
        torch.__version__.split("+")[0] != "2.8.0"
        or torchvision.__version__.split("+")[0] != "0.23.0"
    ):
        raise RuntimeError("Versions attendues : torch 2.8.0 et torchvision 0.23.0.")
    for requirement in (ROOT / "requirements.txt").read_text().splitlines():
        name, version = requirement.split("==")
        if metadata.version(name) != version:
            raise RuntimeError(f"Dépendance différente : {requirement}")
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise RuntimeError(f"{executable} absent du PATH.")
    encoders = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-encoders"], text=True, errors="replace"
    )
    if "libx264" not in encoders:
        raise RuntimeError("FFmpeg doit inclure libx264.")
    if not cpu and (not torch.cuda.is_available() or torch.version.cuda != "12.8"):
        raise RuntimeError(
            "Roue cu128 et GPU NVIDIA opérationnel requis. Vérifier le pilote et nvidia-smi."
        )
    device = torch.device("cpu") if cpu else runtime()
    if not cpu and device.type != "cuda":
        raise RuntimeError("Désactiver VISIONERASE_DEVICE=cpu pour tester le GPU.")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    t = torch.ones((1, 1, 12, 12), device=device, dtype=dtype)
    offsets = torch.zeros((1, 18, 10, 10), device=device, dtype=dtype)
    v = torchvision.ops.deform_conv2d(
        t, offsets, torch.ones((1, 1, 3, 3), device=device, dtype=dtype)
    )
    with sdpa_kernel(SDPBackend.MATH):
        q = torch.ones((1, 2, 9, 16), device=device, dtype=dtype)
        attn = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    if not torch.isfinite(attn).all() or not torch.allclose(v, torch.full_like(v, 9)):
        raise ValueError("Échec des noyaux.")
    info = dict(
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        selected=str(device),
        sdpa_math=True,
        deform_conv2d=True,
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[
            0
        ],
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        cap = torch.cuda.get_device_capability()
        info.update(
            gpu=torch.cuda.get_device_name(),
            vram_total_gib=total / 2**30,
            vram_free_gib=free / 2**30,
            capability=list(cap),
            archs=torch.cuda.get_arch_list(),
            cuda=torch.version.cuda,
        )
    if weights:
        install(check=True)
    info["checkpoints_verified"] = weights
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-weights", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/environment.json")
    a = p.parse_args()
    r = check(a.cpu, not a.no_weights)
    write(a.out, r)
    for k, v in r.items():
        print(f"{k}: {v}")
