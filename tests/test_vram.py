import subprocess
from pathlib import Path

import pytest

from race_engineer import vram
from race_engineer.config import ConversationRuntimeConfig, TtsConfig
from race_engineer.vram import GpuMemory


def _smi(tmp_path: Path, monkeypatch, output: bytes, returncode: int = 0) -> dict[str, str]:
    (tmp_path / "System32").mkdir()
    (tmp_path / "System32/nvidia-smi.exe").write_bytes(b"")

    def run(command, **_):
        assert command[0] == str(tmp_path / "System32/nvidia-smi.exe")
        return subprocess.CompletedProcess(command, returncode, stdout=output, stderr=b"")

    monkeypatch.setattr(vram.subprocess, "run", run)
    return {"SystemRoot": str(tmp_path)}


def _budget(monkeypatch, *, free: int, running: bool, compute: float = 8.6) -> None:
    monkeypatch.setattr(vram, "gpu_memory", lambda: GpuMemory(free, 24_000, compute))
    monkeypatch.setattr(vram, "simulator_running", lambda: running)


def test_reads_the_largest_gpu_and_skips_unreadable_rows(tmp_path, monkeypatch):
    output = b"1900, 2048, 7.5\r\n11719, 16303, 12.0\r\n[N/A], [N/A], [N/A]\r\n"
    environ = _smi(tmp_path, monkeypatch, output)
    assert vram.gpu_memory(environ) == GpuMemory(11719, 16303, 12.0)


@pytest.mark.parametrize(("output", "returncode"), [(b"", 0), (b"error", 9), (b"a, b, c", 0)])
def test_unreadable_gpu_memory_is_unknown(tmp_path, monkeypatch, output, returncode):
    assert vram.gpu_memory(_smi(tmp_path, monkeypatch, output, returncode)) is None


def test_unresponsive_nvidia_smi_is_unknown(tmp_path, monkeypatch):
    environ = _smi(tmp_path, monkeypatch, b"")

    def hang(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(vram.subprocess, "run", hang)
    assert vram.gpu_memory(environ) is None


@pytest.mark.parametrize(
    ("free", "running", "fits"),
    [
        (2250, True, True),
        (2249, True, False),
        (2250, False, False),
        (4298, False, True),
    ],
)
def test_dialogue_needs_weights_context_and_the_iracing_reserve(
    tmp_path, monkeypatch, free, running, fits
):
    # 2 MiB of weights + 1024 MiB for 8192 tokens + 200 MiB = 1226 MiB.
    model = tmp_path / "model.gguf"
    model.write_bytes(bytes(2 * 2**20))
    runtime = ConversationRuntimeConfig(context_size=8192)
    _budget(monkeypatch, free=free, running=running)
    assert vram.dialogue_fits(runtime, model) is fits


@pytest.mark.parametrize(
    ("free", "compute", "precision", "fits"),
    [
        (3424, 8.6, "auto", True),
        (3423, 8.6, "auto", False),
        # Cards before RTX 30 have no native BF16, so the voice loads at FP32.
        (3424, 7.5, "auto", False),
        (4524, 7.5, "auto", True),
        (3424, 8.6, "fp32", False),
    ],
)
def test_speech_need_follows_the_precision_the_gpu_can_run(
    monkeypatch, free, compute, precision, fits
):
    _budget(monkeypatch, free=free, running=True, compute=compute)
    assert vram.speech_fits(TtsConfig(precision=precision)) is fits


def test_unknown_gpu_memory_never_blocks_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(vram, "gpu_memory", lambda: None)
    assert vram.speech_fits(TtsConfig())
    assert vram.dialogue_fits(ConversationRuntimeConfig(), tmp_path / "model.gguf")


def test_simulator_is_found_by_process_name(monkeypatch):
    listed = b'"iRacingSim64DX11.exe","1234","Console","1","4,000,000 K"\r\n'

    def run(command, **_):
        return subprocess.CompletedProcess(command, 0, stdout=listed, stderr=b"")

    monkeypatch.setattr(vram.subprocess, "run", run)
    assert vram.simulator_running()
    listed = b"INFO: No tasks are running which match the specified criteria.\r\n"
    assert not vram.simulator_running()
