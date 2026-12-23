"""Sample process RSS while kernels execute; PyTorch reports its own allocator high-water mark."""

import threading
import psutil


class ResourceSample:
    def __init__(self, device=None):
        self.device = device
        self.stop = threading.Event()
        self.rss = 0
        self.proc = psutil.Process()

    def _poll(self):
        while not self.stop.wait(0.08):
            self.rss = max(self.rss, self.proc.memory_info().rss)

    def __enter__(self):
        if self.device is not None and self.device.type == "cuda":
            import torch

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.rss = self.proc.memory_info().rss
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.gpu = None
        if self.device is not None and self.device.type == "cuda":
            import torch

            torch.cuda.synchronize()
            self.gpu = torch.cuda.max_memory_reserved() / 2**30
        self.stop.set()
        self.thread.join()
        self.ram = max(self.rss, self.proc.memory_info().rss) / 2**20
