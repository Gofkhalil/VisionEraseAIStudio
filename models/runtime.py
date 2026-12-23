"""A worker owns one device and exits after a stage."""

import os
import sys
from backend.common import ASSETS, CFG


def runtime():
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if os.getenv("VISIONERASE_DEVICE") == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    free, total = torch.cuda.mem_get_info()
    budget = min(CFG["gpu_budget_gib"] * 2**30, free - CFG["gpu_headroom_gib"] * 2**30)
    if budget < 3 * 2**30:
        raise RuntimeError(
            "VRAM libre insuffisante. Fermer les applications GPU puis relancer."
        )
    torch.cuda.set_per_process_memory_fraction(min(0.85, budget / total))
    torch.cuda.reset_peak_memory_stats()
    return torch.device("cuda")


def upstream(name):
    folder = ASSETS / name
    if not folder.is_dir():
        raise FileNotFoundError(
            "Exécuter scripts/Install-Models.ps1 pour installer les modèles."
        )
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
