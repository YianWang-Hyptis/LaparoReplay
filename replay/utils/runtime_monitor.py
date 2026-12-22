import time
import json
import threading
import resource
from pathlib import Path
import torch


class RuntimeMonitor:

    def __init__(self, device="cuda:0", sample_interval=0.5):
        self.device = str(device)
        self.sample_interval = float(sample_interval)
        self.start_time = None
        self.end_time = None
        self.peak_cpu_mem_mb = 0.0
        self._stop = False
        self._thread = None

    def _get_cpu_mem_mb(self):
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    def _sample_cpu(self):
        while not self._stop:
            self.peak_cpu_mem_mb = max(self.peak_cpu_mem_mb, self._get_cpu_mem_mb())
            time.sleep(self.sample_interval)

    def start(self):
        self.start_time = time.time()
        self.end_time = None
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(torch.device(self.device).index or 0)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        self.peak_cpu_mem_mb = self._get_cpu_mem_mb()
        self._stop = False
        self._thread = threading.Thread(target=self._sample_cpu, daemon=True)
        self._thread.start()

    def stop(self):
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self.end_time = time.time()
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.peak_cpu_mem_mb = max(self.peak_cpu_mem_mb, self._get_cpu_mem_mb())

    def summary(self):
        if self.end_time is None:
            self.stop()
        out = {
            "time_sec": (
                None
                if self.start_time is None or self.end_time is None
                else float(self.end_time - self.start_time)
            ),
            "peak_cpu_mem_mb": float(self.peak_cpu_mem_mb),
        }
        if self.device.startswith("cuda") and torch.cuda.is_available():
            out.update(
                {
                    "peak_gpu_mem_allocated_mb": float(
                        torch.cuda.max_memory_allocated(self.device) / 1024**2
                    ),
                    "peak_gpu_mem_reserved_mb": float(
                        torch.cuda.max_memory_reserved(self.device) / 1024**2
                    ),
                }
            )
        else:
            out.update({"peak_gpu_mem_allocated_mb": None, "peak_gpu_mem_reserved_mb": None})
        return out


def update_runtime_stats(model_path, stage, stats):
    model_path = Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    stats_path = model_path / "runtime_stats.json"
    if stats_path.exists():
        data = json.loads(stats_path.read_text())
    else:
        data = {}
    data[stage] = stats
    with open(stats_path, "w") as f:
        json.dump(data, f, indent=2)
    return stats_path
