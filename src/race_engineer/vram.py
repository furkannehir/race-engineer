"""Free GPU memory, and whether the local models fit beside iRacing.

The numbers come from nvidia-smi. `llama-server --list-devices` can't be used: on Windows
its free figure ignores what other processes hold. Windows also pages an over-committed
GPU instead of failing the allocation, so the models have to be kept out in advance.
"""

import csv
import logging
import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from race_engineer.config import ConversationRuntimeConfig, TtsConfig

_LOGGER = logging.getLogger(__name__)
_SIMULATOR = "iRacingSim64DX11.exe"
# Kept free for iRacing: to grow into while it runs, or to load into when it starts later.
_RESERVE_RUNNING_MIB = 1024
_RESERVE_NOT_RUNNING_MIB = 3072
# Whole-process peaks measured on CUDA, rounded up. Native BF16 needs compute 8.0 (RTX 30).
_SPEECH_BF16_MIB = 2400
_SPEECH_FP32_MIB = 3500
_BF16_COMPUTE = 8.0
# llama.cpp for Ministral 3B: weights, then KV cache and buffers per context token.
_DIALOGUE_KIB_PER_TOKEN = 128
_DIALOGUE_OVERHEAD_MIB = 200


@dataclass(frozen=True)
class GpuMemory:
    free_mib: int
    total_mib: int
    compute: float


def _run(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", errors="replace")


def gpu_memory(environ: Mapping[str, str] | None = None) -> GpuMemory | None:
    """The largest NVIDIA GPU, or None when its memory can't be read.

    CUDA0 is the fastest GPU, which nvidia-smi doesn't rank; the largest stands in for it.
    """
    env = os.environ if environ is None else environ
    system_root = env.get("SystemRoot") or env.get("SYSTEMROOT") or r"C:\Windows"
    installed = Path(system_root) / "System32/nvidia-smi.exe"
    executable = str(installed) if installed.is_file() else shutil.which("nvidia-smi")
    if executable is None:
        return None
    output = _run([
        executable,
        "--query-gpu=memory.free,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for row in csv.reader((output or "").splitlines()):
        try:
            free, total, compute = row
            gpus.append(GpuMemory(int(free), int(total), float(compute)))
        except ValueError:
            continue
    return max(gpus, key=lambda gpu: gpu.total_mib, default=None)


def simulator_running() -> bool:
    output = _run(["tasklist", "/fi", f"IMAGENAME eq {_SIMULATOR}", "/fo", "csv", "/nh"])
    return _SIMULATOR.lower() in (output or "").lower()


def _fits(component: str, needed_mib: int, gpu: GpuMemory) -> bool:
    running = simulator_running()
    reserve = _RESERVE_RUNNING_MIB if running else _RESERVE_NOT_RUNNING_MIB
    fits = gpu.free_mib >= needed_mib + reserve
    _LOGGER.info(
        "GPU memory budget checked",
        extra={
            "event": "vram_budget",
            "component": component,
            "fits": fits,
            "free_mib": gpu.free_mib,
            "needed_mib": needed_mib,
            "reserve_mib": reserve,
            "simulator_running": running,
        },
    )
    return fits


def dialogue_fits(runtime: ConversationRuntimeConfig, model_path: Path) -> bool:
    """Whether the dialogue model fits. Unknown memory counts as fitting."""
    gpu = gpu_memory()
    if gpu is None or not model_path.is_file():
        return True
    needed = (
        model_path.stat().st_size // 2**20
        + runtime.context_size * _DIALOGUE_KIB_PER_TOKEN // 1024
        + _DIALOGUE_OVERHEAD_MIB
    )
    return _fits("dialogue", needed, gpu)


def speech_fits(tts: TtsConfig) -> bool:
    """Whether the voice fits in what the dialogue model left. Unknown counts as fitting."""
    gpu = gpu_memory()
    if gpu is None:
        return True
    fp32 = tts.precision == "fp32" or gpu.compute < _BF16_COMPUTE
    return _fits("speech", _SPEECH_FP32_MIB if fp32 else _SPEECH_BF16_MIB, gpu)
