from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HardwareProfile:
    gpu_name: str
    vendor: str
    vram_gb: float
    ram_gb: float
    gpu_count: int
    bandwidth_gbs: float
    unified: bool
    cpu_cores: int
    disk_free_gb: float
    models_dir: str
    ollama_available: bool
    ollama_models: list[str]
    detection_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_BANDWIDTH_RULES: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"h100", re.I), 3350.0),
    (re.compile(r"a100", re.I), 1935.0),
    (re.compile(r"rtx\s*5090", re.I), 1792.0),
    (re.compile(r"rtx\s*5080", re.I), 960.0),
    (re.compile(r"rtx\s*5070\s*ti", re.I), 896.0),
    (re.compile(r"rtx\s*5070", re.I), 672.0),
    (re.compile(r"rtx\s*4090\s*laptop", re.I), 576.0),
    (re.compile(r"rtx\s*4090", re.I), 1008.0),
    (re.compile(r"rtx\s*4080", re.I), 717.0),
    (re.compile(r"rtx\s*4070\s*ti", re.I), 672.0),
    (re.compile(r"rtx\s*4070\s*laptop", re.I), 256.0),
    (re.compile(r"rtx\s*4070", re.I), 504.0),
    (re.compile(r"rtx\s*4060", re.I), 272.0),
    (re.compile(r"rtx\s*3090", re.I), 936.0),
    (re.compile(r"rtx\s*3080", re.I), 760.0),
    (re.compile(r"rtx\s*3070", re.I), 448.0),
    (re.compile(r"rtx\s*3060\s*ti", re.I), 448.0),
    (re.compile(r"rtx\s*3060", re.I), 360.0),
    (re.compile(r"rtx\s*3050", re.I), 224.0),
    (re.compile(r"rtx\s*2080", re.I), 616.0),
    (re.compile(r"rx\s*7900", re.I), 960.0),
    (re.compile(r"rx\s*7800|rx\s*6800|rx\s*6900", re.I), 512.0),
    (re.compile(r"t4\b", re.I), 320.0),
)


def estimate_gpu_bandwidth(gpu_name: str, unified: bool = False) -> float:
    for pattern, bw in _BANDWIDTH_RULES:
        if pattern.search(gpu_name):
            return bw
    if unified or "apple" in gpu_name.lower():
        return 300.0
    if "rtx" in gpu_name.lower() or "radeon rx" in gpu_name.lower():
        return 320.0
    return 72.0


def parse_nvidia_smi_csv(output: str) -> tuple[str, float, int] | None:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    names: list[str] = []
    total_mib = 0.0
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        names.append(parts[0])
        m = re.search(r"(\d+(?:\.\d+)?)", parts[1])
        if m:
            total_mib += float(m.group(1))
    if not names or total_mib <= 0:
        return None
    vram_gb = round(total_mib / 1024.0, 1)
    gpu_count = len(names)
    primary = names[0]
    display_name = primary if gpu_count == 1 else f"{gpu_count}x {primary}"
    return display_name, vram_gb, gpu_count


def _detect_system_ram_gb() -> float:
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024.0 ** 3), 1)
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=4).strip()
            return round(int(out) / (1024.0 ** 3), 1)
        except Exception:
            pass
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(re.findall(r"\d+", line)[0])
                        return round(kb / (1024.0 ** 2), 1)
        except Exception:
            pass
    return 16.0


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def _detect_nvidia_gpu() -> tuple[str, float, int] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
            creationflags=_no_window_flags(),
        )
        return parse_nvidia_smi_csv(out)
    except Exception:
        return None


def _detect_windows_wmi_gpu() -> tuple[str, float] | None:
    if sys.platform != "win32":
        return None
    try:
        ps = shutil.which("powershell") or "powershell"
        cmd = [
            ps,
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM | ConvertTo-Json -Compress",
        ]
        out = subprocess.check_output(
            cmd,
            text=True,
            timeout=6,
            stderr=subprocess.DEVNULL,
            creationflags=_no_window_flags(),
        ).strip()
        if not out:
            return None
        import json

        data = json.loads(out)
        name = str(data.get("Name") or "Windows GPU")
        adapter_ram = float(data.get("AdapterRAM") or 0)
        vram_gb = round(adapter_ram / (1024.0 ** 3), 1) if adapter_ram > 0 else 4.0
        return name, vram_gb
    except Exception:
        return None


def _detect_ollama_status() -> tuple[bool, list[str]]:
    ollama = shutil.which("ollama")
    if not ollama:
        return False, []
    try:
        import json
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.35) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [str(m.get("name")) for m in (data.get("models") or []) if m.get("name")]
            return True, models
    except Exception:
        return True, []


def get_default_models_dir(custom_dir: str | None = None) -> Path:
    if custom_dir:
        path = Path(custom_dir).expanduser().resolve()
    else:
        path = Path.home() / ".finetune-fit" / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_hardware(models_dir: str | None = None) -> HardwareProfile:
    target_dir = get_default_models_dir(models_dir)
    usage = shutil.disk_usage(target_dir)
    disk_free_gb = round(usage.free / (1024.0 ** 3), 1)
    ram_gb = _detect_system_ram_gb()
    cores = os.cpu_count() or 8
    ollama_ok, ollama_models = _detect_ollama_status()

    nvidia = _detect_nvidia_gpu()
    if nvidia is not None:
        gpu_name, total_vram, gpu_count = nvidia
        return HardwareProfile(
            gpu_name=gpu_name,
            vendor="nvidia",
            vram_gb=total_vram,
            ram_gb=ram_gb,
            gpu_count=gpu_count,
            bandwidth_gbs=estimate_gpu_bandwidth(gpu_name, unified=False),
            unified=False,
            cpu_cores=cores,
            disk_free_gb=disk_free_gb,
            models_dir=str(target_dir),
            ollama_available=ollama_ok,
            ollama_models=ollama_models,
            detection_source="nvidia-smi",
        )

    if sys.platform == "darwin":
        brand = "Apple GPU"
        try:
            brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=4).strip()
        except Exception:
            pass
        unified = "apple" in brand.lower()
        bw = 546.0 if ("max" in brand.lower() or "ultra" in brand.lower()) else (400.0 if "pro" in brand.lower() else 150.0)
        return HardwareProfile(
            gpu_name=brand,
            vendor="apple" if unified else "integrated",
            vram_gb=ram_gb if unified else 4.0,
            ram_gb=ram_gb,
            gpu_count=1,
            bandwidth_gbs=bw if unified else 80.0,
            unified=unified,
            cpu_cores=cores,
            disk_free_gb=disk_free_gb,
            models_dir=str(target_dir),
            ollama_available=ollama_ok,
            ollama_models=ollama_models,
            detection_source="sysctl",
        )

    wmi = _detect_windows_wmi_gpu()
    if wmi is not None:
        gpu_name, vram_gb = wmi
        return HardwareProfile(
            gpu_name=gpu_name,
            vendor="amd" if "radeon" in gpu_name.lower() else "intel" if "intel" in gpu_name.lower() else "gpu",
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            gpu_count=1,
            bandwidth_gbs=estimate_gpu_bandwidth(gpu_name, unified=False),
            unified=False,
            cpu_cores=cores,
            disk_free_gb=disk_free_gb,
            models_dir=str(target_dir),
            ollama_available=ollama_ok,
            ollama_models=ollama_models,
            detection_source="windows-cim",
        )

    return HardwareProfile(
        gpu_name="CPU Modu (Ayrık GPU Algılanmadı)",
        vendor="cpu",
        vram_gb=0.0,
        ram_gb=ram_gb,
        gpu_count=0,
        bandwidth_gbs=48.0,
        unified=False,
        cpu_cores=cores,
        disk_free_gb=disk_free_gb,
        models_dir=str(target_dir),
        ollama_available=ollama_ok,
        ollama_models=ollama_models,
        detection_source="cpu-fallback",
    )
