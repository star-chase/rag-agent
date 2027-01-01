"""Benchmark hardware, ONNX Runtime provider, and GPU telemetry helpers."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import threading
import time
from pathlib import Path


def parse_providers_env(env_name: str, default: str | None = None) -> list[str] | None:
    raw = os.environ.get(env_name, default)
    if not raw:
        return None
    items = [p.strip() for p in str(raw).split(",") if p.strip()]
    return items or None


def prepare_ort_for_providers(providers: list[str] | None) -> None:
    if providers is not None and "CUDAExecutionProvider" not in providers:
        return
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
            ort.preload_dlls()
    except Exception:
        pass


def get_session_providers(model) -> list[str]:
    try:
        inner = getattr(model, "model", None)
        session = getattr(inner, "model", None)
        if session is not None and hasattr(session, "get_providers"):
            return [str(p) for p in session.get_providers()]
    except Exception:
        pass
    return []


def get_gpu_info() -> dict | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 3:
            return {
                "name": parts[0],
                "driver_version": parts[1],
                "memory_total_mib": int(float(parts[2])),
            }
    except Exception:
        return None
    return None


def sample_gpu_now() -> dict | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        def _num(val: str) -> float | None:
            try:
                return float(val)
            except Exception:
                return None

        return {
            "memory_used_mib": _num(parts[0]) if len(parts) > 0 else None,
            "utilization_gpu_pct": _num(parts[1]) if len(parts) > 1 else None,
            "temperature_c": _num(parts[2]) if len(parts) > 2 else None,
            "power_draw_w": _num(parts[3]) if len(parts) > 3 else None,
        }
    except Exception:
        return None


class GpuMonitor:
    """Background GPU sampler using nvidia-smi during a benchmark window."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict] = []

    def __enter__(self) -> GpuMonitor:
        if get_gpu_info() is None:
            return self
        self._stop.clear()
        self.samples = []

        def _loop():
            while not self._stop.is_set():
                s = sample_gpu_now()
                if s is not None:
                    self.samples.append(s)
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict | None:
        if not self.samples:
            return None

        def _vals(k: str) -> list[float]:
            return [s[k] for s in self.samples if s.get(k) is not None]

        mem = _vals("memory_used_mib")
        util = _vals("utilization_gpu_pct")
        temp = _vals("temperature_c")
        pwr = _vals("power_draw_w")
        return {
            "samples": len(self.samples),
            "peak_memory_used_mib": round(max(mem), 1) if mem else None,
            "mean_memory_used_mib": round(sum(mem) / len(mem), 1) if mem else None,
            "peak_utilization_gpu_pct": round(max(util), 1) if util else None,
            "mean_utilization_gpu_pct": round(sum(util) / len(util), 1) if util else None,
            "max_temperature_c": round(max(temp), 1) if temp else None,
            "mean_power_draw_w": round(sum(pwr) / len(pwr), 1) if pwr else None,
            "peak_power_draw_w": round(max(pwr), 1) if pwr else None,
        }


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def get_git_info(root: Path | None = None) -> dict:
    cwd = str(root) if root else None
    commit = branch = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, text=True).strip()
    except Exception:
        pass
    return {"commit": commit, "branch": branch}


def get_hardware_info(root: Path | None = None) -> dict:
    cpu_model = platform.processor() or "unknown"
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
                break
    except Exception:
        pass

    ort_ver = None
    avail_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_ver = getattr(ort, "__version__", None)
        avail_providers = list(ort.get_available_providers())
    except Exception:
        pass

    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": get_gpu_info(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort_ver,
        "onnxruntime_package": (
            "onnxruntime-gpu"
            if _pkg_version("onnxruntime-gpu")
            else ("onnxruntime" if _pkg_version("onnxruntime") else None)
        ),
        "fastembed_package": (
            "fastembed-gpu"
            if _pkg_version("fastembed-gpu")
            else ("fastembed" if _pkg_version("fastembed") else None)
        ),
        "fastembed_version": _pkg_version("fastembed-gpu") or _pkg_version("fastembed"),
        "available_providers": avail_providers,
        "git": get_git_info(root),
        "timestamp_utc8": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
