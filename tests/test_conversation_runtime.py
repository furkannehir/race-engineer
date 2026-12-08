import asyncio
import subprocess
from pathlib import Path

import pytest

from race_engineer.config import ConversationConfig, ConversationRuntimeConfig
from race_engineer.conversation.runtime import (
    ConversationRuntimeError,
    ConversationServer,
    RuntimeCandidate,
    RuntimeProbe,
    probe_runtime,
    runtime_candidates,
    server_command,
)


@pytest.fixture(autouse=True)
def unknown_gpu_memory(monkeypatch):
    """Keep these tests independent of how full this machine's GPU is."""
    monkeypatch.setattr("race_engineer.vram.gpu_memory", lambda: None)


def runtime_config(tmp_path: Path, **changes: object) -> ConversationRuntimeConfig:
    values: dict[str, object] = {
        "mode": "gpu",
        "cpu_executable_path": tmp_path / "cpu-server.exe",
        "accelerated_executable_path": tmp_path / "gpu-server.exe",
        "accelerated_backend": "cuda",
        "model_path": tmp_path / "model.gguf",
        "probe_timeout_s": 0.1,
        "startup_timeout_s": 0.1,
        "shutdown_timeout_s": 0.1,
    }
    values.update(changes)
    return ConversationRuntimeConfig.model_validate(values)


def test_runtime_probe_reads_only_reported_device_section(tmp_path, monkeypatch):
    executable = tmp_path / "llama-server.exe"
    executable.touch()

    def run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0],
            0,
            stdout=b"loader: harmless log\nAvailable devices:\n  CUDA0: NVIDIA Test GPU\n",
            stderr=b"",
        )

    monkeypatch.setattr("race_engineer.conversation.runtime.subprocess.run", run)
    assert probe_runtime(executable, 1) == RuntimeProbe(("CUDA0",))


def test_runtime_probe_timeout_is_bounded(tmp_path, monkeypatch):
    executable = tmp_path / "llama-server.exe"
    executable.touch()

    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr("race_engineer.conversation.runtime.subprocess.run", run)
    assert probe_runtime(executable, 0.1) == RuntimeProbe((), "runtime_probe_timeout")


def test_accelerator_probe_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    config = runtime_config(tmp_path)
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.probe_runtime",
        lambda *_: RuntimeProbe((), "no_gpu_device"),
    )
    candidates, reason = asyncio.run(runtime_candidates(tmp_path, config))
    assert [candidate.mode for candidate in candidates] == ["cpu"]
    assert reason == "no_gpu_device"


def test_required_accelerator_fails_closed(tmp_path, monkeypatch):
    config = runtime_config(tmp_path, fallback_to_cpu=False)
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.probe_runtime",
        lambda *_: RuntimeProbe((), "no_gpu_device"),
    )
    with pytest.raises(ConversationRuntimeError, match="no_gpu_device"):
        asyncio.run(runtime_candidates(tmp_path, config))


def test_unknown_configured_device_falls_back_to_cpu(tmp_path, monkeypatch):
    config = runtime_config(tmp_path, device="CUDA1")
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.probe_runtime",
        lambda *_: RuntimeProbe(("CUDA0",)),
    )
    candidates, reason = asyncio.run(runtime_candidates(tmp_path, config))
    assert [candidate.mode for candidate in candidates] == ["cpu"]
    assert reason == "configured_device_unavailable"


def test_dialogue_stays_off_a_gpu_without_room_unless_the_gpu_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.probe_runtime",
        lambda *_: RuntimeProbe(("CUDA0",)),
    )
    seen = []

    def too_full(runtime, model_path):
        seen.append(model_path)
        return False

    monkeypatch.setattr("race_engineer.vram.dialogue_fits", too_full)
    candidates, reason = asyncio.run(runtime_candidates(tmp_path, runtime_config(tmp_path)))
    assert [candidate.mode for candidate in candidates] == ["cpu"]
    assert reason == "insufficient_vram" and seen == [tmp_path / "model.gguf"]

    strict = runtime_config(tmp_path, fallback_to_cpu=False)
    candidates, reason = asyncio.run(runtime_candidates(tmp_path, strict))
    assert [candidate.mode for candidate in candidates] == ["gpu"] and reason is None


def test_server_command_keeps_cpu_baseline_and_allows_explicit_gpu_device(tmp_path):
    runtime = runtime_config(tmp_path, device="CUDA0", gpu_layers=24)
    config = ConversationConfig(model="local-test", port=9000, runtime=runtime)
    cpu = RuntimeCandidate("cpu", tmp_path / "cpu.exe", tmp_path / "model.gguf", "cpu", None, 0)
    gpu = RuntimeCandidate(
        "gpu", tmp_path / "gpu.exe", tmp_path / "model.gguf", "cuda", "CUDA0", 24
    )
    cpu_command = server_command(cpu, config)
    gpu_command = server_command(gpu, config)
    assert cpu_command[cpu_command.index("--n-gpu-layers") + 1] == "0"
    assert "--device" not in cpu_command
    assert gpu_command[gpu_command.index("--n-gpu-layers") + 1] == "24"
    assert gpu_command[gpu_command.index("--device") + 1] == "CUDA0"
    assert gpu_command[gpu_command.index("--alias") + 1] == "local-test"


def test_failed_accelerated_start_retries_cpu_once(tmp_path, monkeypatch):
    for name in ("cpu-server.exe", "gpu-server.exe", "model.gguf"):
        (tmp_path / name).touch()
    config = ConversationConfig(runtime=runtime_config(tmp_path))
    events: list[tuple[str, str]] = []
    spawned: list[str] = []

    class Process:
        def __init__(self, returncode: int | None) -> None:
            self.returncode = returncode

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            return self.returncode or 0

    monkeypatch.setattr(
        "race_engineer.conversation.runtime.probe_runtime",
        lambda *_: RuntimeProbe(("CUDA0",)),
    )
    readiness = iter((False, True))
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.model_ready", lambda *_: next(readiness)
    )

    async def spawn(executable, *args, **kwargs):
        del args, kwargs
        spawned.append(Path(executable).name)
        return Process(1 if "gpu" in Path(executable).name else None)

    monkeypatch.setattr("race_engineer.conversation.runtime.start_owned_process", spawn)

    async def exercise() -> None:
        server = ConversationServer(tmp_path, config, notify=lambda *event: events.append(event))
        await server.start()
        assert server.effective is not None and server.effective.mode == "cpu"
        await server.aclose()

    asyncio.run(exercise())
    assert spawned == ["gpu-server.exe", "cpu-server.exe"]
    assert ("compute", "cpu:model_startup_failed") in events
    assert events[-1] == ("compute", "cpu:cpu")


class LiveProcess:
    """A server process that runs until the test or the owner ends it."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.gone = asyncio.Event()

    def die(self, code: int = -1073740791) -> None:
        self.returncode = code
        self.gone.set()

    def terminate(self) -> None:
        self.die(0)

    kill = terminate

    async def wait(self) -> int | None:
        await self.gone.wait()
        return self.returncode


def running_server(tmp_path, monkeypatch, *, cpu_starts=True, **changes):
    for name in ("cpu-server.exe", "gpu-server.exe", "model.gguf"):
        (tmp_path / name).touch()
    if not cpu_starts:
        (tmp_path / "cpu-server.exe").unlink()
    config = ConversationConfig(runtime=runtime_config(tmp_path, **changes))
    events: list[tuple[str, str]] = []
    spawned: list[tuple[str, LiveProcess]] = []
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.probe_runtime",
        lambda *_: RuntimeProbe(("CUDA0",)),
    )
    # A dead server's port stops answering, so readiness follows the newest process.
    monkeypatch.setattr(
        "race_engineer.conversation.runtime.model_ready",
        lambda *_: bool(spawned) and spawned[-1][1].returncode is None,
    )

    async def spawn(executable, *args, **kwargs):
        del args, kwargs
        spawned.append((Path(executable).name, LiveProcess()))
        return spawned[-1][1]

    monkeypatch.setattr("race_engineer.conversation.runtime.start_owned_process", spawn)
    server = ConversationServer(tmp_path, config, notify=lambda *event: events.append(event))
    return server, spawned, events


def test_gpu_server_that_dies_mid_session_restarts_on_cpu(tmp_path, monkeypatch, caplog):
    server, spawned, events = running_server(tmp_path, monkeypatch)

    async def exercise() -> None:
        await server.start()
        assert events[-1] == ("compute", "gpu:cuda")
        lost = asyncio.create_task(server.gpu_lost())
        await asyncio.sleep(0)
        spawned[0][1].die()
        assert await lost
        assert await server.restart_on_cpu()
        assert server.effective is not None and server.effective.mode == "cpu"
        await server.aclose()

    with caplog.at_level("INFO"):
        asyncio.run(asyncio.wait_for(exercise(), 5))
    assert [name for name, _ in spawned] == ["gpu-server.exe", "cpu-server.exe"]
    assert events[-2:] == [("compute", "cpu:gpu_process_exited"), ("compute", "cpu:cpu")]
    record = next(
        r for r in caplog.records if getattr(r, "event", "") == "conversation_runtime_exited"
    )
    assert record.exit_code == -1073740791 and record.recoverable is True


@pytest.mark.parametrize("changes", [{"mode": "cpu"}, {"fallback_to_cpu": False}])
def test_server_that_cannot_fall_back_says_the_model_stopped(tmp_path, monkeypatch, changes):
    server, spawned, events = running_server(tmp_path, monkeypatch, **changes)

    async def exercise() -> None:
        await server.start()
        lost = asyncio.create_task(server.gpu_lost())
        await asyncio.sleep(0)
        spawned[0][1].die()
        assert not await lost
        await server.aclose()

    asyncio.run(asyncio.wait_for(exercise(), 5))
    assert len(spawned) == 1
    assert events[-1] == (
        "notice", "The dialogue model stopped. Stop and start the engineer."
    )


def test_stopping_the_session_is_not_a_lost_server(tmp_path, monkeypatch):
    server, spawned, events = running_server(tmp_path, monkeypatch)

    async def exercise() -> None:
        await server.start()
        lost = asyncio.create_task(server.gpu_lost())
        await asyncio.sleep(0)
        await server.aclose()
        assert not await lost

    asyncio.run(asyncio.wait_for(exercise(), 5))
    assert len(spawned) == 1 and events[-1] == ("compute", "gpu:cuda")


def test_failed_cpu_restart_is_reported_without_ending_the_session(tmp_path, monkeypatch):
    server, spawned, events = running_server(tmp_path, monkeypatch, cpu_starts=False)

    async def exercise() -> None:
        await server.start()
        spawned[0][1].die()
        assert await server.gpu_lost()
        assert not await server.restart_on_cpu()
        assert server.process is None

    asyncio.run(asyncio.wait_for(exercise(), 5))
    assert events[-1][0] == "notice" and "couldn't restart on CPU" in events[-1][1]


def test_external_server_is_never_watched(tmp_path, monkeypatch):
    server, spawned, _ = running_server(tmp_path, monkeypatch)
    monkeypatch.setattr("race_engineer.conversation.runtime.model_ready", lambda *_: True)

    async def exercise() -> None:
        await server.start()
        assert not await server.gpu_lost()

    asyncio.run(asyncio.wait_for(exercise(), 5))
    assert not spawned


def test_controlled_trial_refuses_external_server_without_spawning_or_stopping_it(
    tmp_path, monkeypatch
):
    config = ConversationConfig(runtime=runtime_config(tmp_path, reuse_external_server=False))
    monkeypatch.setattr("race_engineer.conversation.runtime.model_ready", lambda *_: True)

    async def forbidden(*args, **kwargs):
        pytest.fail("must never spawn a second server on the occupied trial port")

    monkeypatch.setattr("race_engineer.conversation.runtime.start_owned_process", forbidden)

    async def exercise():
        server = ConversationServer(tmp_path, config)
        with pytest.raises(ConversationRuntimeError, match="model_port_already_in_use"):
            await server.start()
        assert server.process is server.effective is None
        await server.aclose()  # Must leave the external server untouched.

    asyncio.run(exercise())


def test_default_launcher_preserves_explicit_unmanaged_external_reuse(tmp_path, monkeypatch):
    config = ConversationConfig(runtime=runtime_config(tmp_path))
    monkeypatch.setattr("race_engineer.conversation.runtime.model_ready", lambda *_: True)
    notices = []

    async def exercise():
        server = ConversationServer(tmp_path, config, notify=lambda *row: notices.append(row))
        await server.start()
        assert server.process is server.effective is None
        await server.aclose()

    asyncio.run(exercise())
    assert notices == [("compute", "external:unmanaged")]
