"""One persistent local speech backend, shared by both radio output paths."""

import asyncio
import json
import logging
import os
import subprocess
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import cast

from race_engineer.config import TtsConfig
from race_engineer.core.contracts import PlaybackResult, Utterance
from race_engineer.core.conversation import ConversationReply, RadioLanguage
from race_engineer.core.enums import PlaybackStatus
from race_engineer.core.speech_output import SpeechOutputError, SpeechOutputResult
from race_engineer.processes import start_owned_process
from race_engineer.radio_diagnostics import radio_event
from race_engineer.tts_metadata import CHATTERBOX_VERSION, model_files

_LOGGER = logging.getLogger(__name__)


class ChatterboxSpeechBackend:
    """A session owns this instance. No torch imports, synthesis or playback in the host."""

    def __init__(
        self,
        config: TtsConfig,
        *,
        notice: Callable[[str], None] | None = None,
        activity: Callable[[str], None] | None = None,
        fits_gpu: Callable[[TtsConfig], bool] | None = None,
    ) -> None:
        self._config = config
        self._fits_gpu = fits_gpu
        self._notice = notice
        self._activity_sink = activity
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._failed: str | None = None
        self._closed = False
        self._sequence = 0
        self._recovering = False
        self._cpu_only = False
        self.effective_device: str | None = None
        self.effective_precision: str | None = None

    def _report(self, message: str) -> None:
        _LOGGER.warning(message, extra={"event": "tts_notice"})
        print(message, flush=True)
        if self._notice is not None:
            try:
                self._notice(message)
            except Exception:
                _LOGGER.warning(
                    "TTS notice delivery unavailable", extra={"event": "tts_notice_failed"}
                )

    @property
    def worker_pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def _activity(self, value: str) -> None:
        if self._activity_sink is not None:
            try:
                self._activity_sink(value)
            except Exception:
                _LOGGER.warning("Speech status unavailable", extra={"event": "tts_activity_failed"})

    async def _stop(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.wait()

    async def _read(self) -> dict[str, object]:
        if self._process is None or self._process.stdout is None:
            raise SpeechOutputError("tts_worker_exited")
        line = await self._process.stdout.readline()
        if not line:
            raise SpeechOutputError("tts_worker_exited")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise SpeechOutputError("tts_protocol_error")
        return value

    async def _send(self, payload: dict[str, object]) -> None:
        if self._process is None or self._process.stdin is None:
            raise SpeechOutputError("tts_worker_exited")
        data = json.dumps(payload, ensure_ascii=True).encode("utf-8") + b"\n"
        if len(data) > 16_384:
            raise SpeechOutputError("tts_request_too_large")
        self._process.stdin.write(data)
        await self._process.stdin.drain()

    def _replaceable(self, error: BaseException) -> bool:
        """Whether this error means a GPU worker died that recover_on_cpu will replace."""
        return (
            isinstance(error, SpeechOutputError)
            and str(error) == "tts_worker_exited"
            and self._recovering
            and self.effective_device == "cuda"
        )

    async def recover_on_cpu(self) -> bool:
        """Wait for a running GPU worker to die, then replace it with a CPU worker.

        Returns False when there is nothing to replace: a CPU worker, a required GPU, a
        session that is closing, or a worker that was stopped for misbehaving. The caller
        owns this startup, so an interruptible radio job can't cancel it.
        """
        process = self._process
        if (
            process is None
            or self.effective_device != "cuda"
            or not self._config.fallback_to_cpu
        ):
            return False
        self._recovering = True
        try:
            await process.wait()
            async with self._lock:
                if self._closed or self._failed is not None:
                    return False
                _LOGGER.warning(
                    "GPU speech worker exited; restarting on CPU",
                    extra={
                        "event": "tts_compute_fallback",
                        "reason": "gpu_process_exited",
                        "exit_code": process.returncode,
                    },
                )
                await self._stop()
                self.effective_device = None
                self._cpu_only = True
                await self._ensure_started()
                return True
        finally:
            self._recovering = False

    async def _start(self) -> None:
        if self._closed:
            raise SpeechOutputError("tts_closed")
        if self._failed is not None:
            raise SpeechOutputError(self._failed)
        if self._process is None and self._recovering and self.effective_device == "cuda":
            # The dead GPU worker's CPU replacement hasn't started yet.
            raise SpeechOutputError("tts_worker_exited")
        if self._process is not None:
            if self._process.returncode is not None:
                raise SpeechOutputError("tts_worker_exited")
            return
        if not self._config.enabled:
            raise SpeechOutputError("tts_disabled")
        worker = self._config.worker_path
        runtime = worker or self._config.python_path
        if not runtime.is_file():
            raise SpeechOutputError("tts_runtime_missing")
        if any(
            not (self._config.model_path / name).is_file()
            for name in model_files(self._config.model_variant)
        ):
            raise SpeechOutputError("tts_model_missing")
        command = (
            [str(worker.resolve())]
            if worker
            else [str(runtime.resolve()), "-u", "-m", "race_engineer.tts.chatterbox_worker"]
        )
        device = self._config.device
        low_vram = (
            device == "auto"
            and not self._cpu_only
            and self._config.fallback_to_cpu
            and self._fits_gpu is not None
            and not await asyncio.to_thread(self._fits_gpu, self._config)
        )
        if low_vram or self._cpu_only:
            device = "cpu"
        arguments = [
            *command,
            "--model",
            str(self._config.model_path.resolve()),
            "--device",
            device,
            "--precision",
            self._config.precision,
            "--threads",
            str(self._config.threads),
            "--volume",
            str(self._config.volume),
        ]
        if self._config.model_variant == "v3":
            arguments.extend(("--model-variant", "v3"))
        if not self._config.fallback_to_cpu:
            arguments.append("--no-cpu-fallback")
        if self._config.output_device is not None:
            arguments.extend(("--output-device", str(self._config.output_device)))
        environment = dict(os.environ)
        environment.update(
            PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DO_NOT_TRACK="1"
        )
        self._process = await start_owned_process(
            *arguments,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=environment,
            limit=16_384,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        ready = await self._read()
        if ready.get("ready") is not True or ready.get("version") != CHATTERBOX_VERSION:
            allowed = {
                "tts_version_mismatch",
                "tts_model_missing",
                "tts_default_voice_missing",
                "tts_cuda_unavailable",
                "tts_languages_missing",
                "tts_bf16_unavailable",
                "tts_precision_invalid",
                "tts_model_variant_unsupported",
                "tts_default_voice_layout_unsupported",
                "tts_dependency_missing",
                "tts_package_metadata_missing",
            }
            reason = ready.get("error")
            exception_type = ready.get("exception_type")
            _LOGGER.error(
                "local speech initialization failed",
                extra={
                    "event": "tts_worker_startup_failed",
                    "reason": str(reason) if reason in allowed else "tts_model_load_failed",
                    "exception_type": exception_type
                    if isinstance(exception_type, str)
                    and exception_type.isidentifier()
                    and len(exception_type) <= 100
                    else None,
                },
            )
            raise SpeechOutputError(str(reason) if reason in allowed else "tts_model_load_failed")
        if ready.get("model_variant", "v2") != self._config.model_variant:
            raise SpeechOutputError("tts_model_variant_mismatch")
        if ready.get("device") not in {"cpu", "cuda"}:
            raise SpeechOutputError("tts_protocol_error")
        self.effective_device = str(ready["device"])
        self.effective_precision = str(ready.get("precision"))
        if (
            self.effective_precision not in {"fp32", "bf16"}
            or ready.get("decoder_precision") != "fp32"
        ):
            raise SpeechOutputError("tts_precision_invalid")
        expected_precision = "fp32" if self.effective_device == "cpu" else self._config.precision
        if expected_precision != "auto" and self.effective_precision != expected_precision:
            raise SpeechOutputError("tts_precision_invalid")
        if self.effective_device == "cpu":
            self._report(
                "Not enough free GPU memory for the voice, using CPU; speech will be slower."
                if low_vram
                else "The GPU voice stopped. Using CPU; speech will be slower."
                if self._cpu_only
                else "Chatterbox is using FP32 CPU (selected or CUDA unavailable/insufficient "
                "memory); real-time speech performance is not guaranteed."
            )
        elif ready.get("warning"):
            self._report(str(ready["warning"]))
        _LOGGER.info(
            "Chatterbox default voice ready",
            extra={
                "event": "tts_ready",
                "model_variant": self._config.model_variant,
                "worker_pid": self.worker_pid,
                "cuda_allocated_mib": ready.get("cuda_allocated_mib"),
                "cuda_reserved_mib": ready.get("cuda_reserved_mib"),
                "device": self.effective_device,
                "precision": self.effective_precision,
                "decoder_precision": "fp32",
                "reference_modules_device": ready.get("reference_modules_device"),
                "version": CHATTERBOX_VERSION,
                "initialization_ms": ready.get("initialization_ms"),
            },
        )

    async def _ensure_started(self) -> None:
        try:
            await asyncio.wait_for(self._start(), self._config.startup_timeout_s)
        except BaseException as error:
            await self._stop()
            if self._replaceable(error):
                raise
            self._failed = (
                str(error)
                if isinstance(error, SpeechOutputError)
                else "tts_startup_timeout"
                if isinstance(error, TimeoutError)
                else "tts_start_failed"
            )
            if not isinstance(error, asyncio.CancelledError):
                recovery = (
                    "Update or reinstall Pitward; check the local application logs."
                    if self._config.worker_path
                    else "Run scripts/setup_radio_tts.py."
                )
                self._report(
                    f"Speech unavailable ({self._failed}). {recovery} "
                    "Telemetry and text replies remain active. No alternate voice is used."
                )
                raise SpeechOutputError(self._failed) from error
            raise

    async def start(self) -> None:
        async with self._lock:
            await self._ensure_started()

    @staticmethod
    def _worker_error(error: Exception) -> SpeechOutputError:
        if isinstance(error, SpeechOutputError):
            return error
        # Writing to a worker that just died fails on the pipe, before any EOF is read.
        return SpeechOutputError(
            "tts_worker_exited" if isinstance(error, OSError) else "tts_protocol_error"
        )

    async def _cancel_request(self, identifier: int) -> None:
        await self._send({"command": "cancel", "id": identifier})
        while True:
            response = await self._read()
            if response.get("id") != identifier:
                raise SpeechOutputError("tts_protocol_error")
            if response.get("cancel_ack") is True:
                return

    async def _cleanup_cancelled(self, identifier: int) -> None:
        # Do not release the shared radio floor until the worker confirms that both
        # generation and output stopped. Repeated cancellation cannot detach cleanup.
        cleanup = asyncio.create_task(
            asyncio.wait_for(self._cancel_request(identifier), self._config.shutdown_timeout_s)
        )
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        try:
            cleanup.result()
        except Exception as error:
            if self._replaceable(self._worker_error(error)):
                await self._stop()
                return
            self._failed = "tts_cancel_failed"
            await self._stop()
            self._report(
                "Speech worker could not stop safely; speech disabled until session restart."
            )

    async def speak(
        self,
        reply: ConversationReply,
        *,
        play_audio: bool = True,
        before_playback: Callable[[], bool] | None = None,
        preparation_timeout_s: float | None = None,
    ) -> SpeechOutputResult:
        async with self._lock:
            await self._ensure_started()
            self._sequence += 1
            identifier = self._sequence
            sent = False

            async def exchange() -> SpeechOutputResult:
                nonlocal sent
                await self._send(
                    {
                        "id": identifier,
                        "text": reply.text,
                        "language": reply.language,
                        "play_audio": play_audio,
                        "defer_playback": play_audio,
                    }
                )
                sent = True
                self._activity("preparing")
                if preparation_timeout_s is None:
                    response = await self._read()
                else:
                    try:
                        response = await asyncio.wait_for(self._read(), preparation_timeout_s)
                    except TimeoutError as error:
                        radio_event("radio_tts_discarded", reason="preparation_timeout")
                        await self._cleanup_cancelled(identifier)
                        raise SpeechOutputError("tts_reply_expired") from error
                if response.get("id") != identifier:
                    raise SpeechOutputError("tts_protocol_error")
                if play_audio:
                    if response.get("prepared") is not True:
                        raise SpeechOutputError("tts_generation_or_playback_failed")
                    radio_event(
                        "radio_tts_prepared",
                        synthesis_ms=response.get("synthesis_ms"),
                        audio_duration_s=response.get("audio_duration_s"),
                    )
                    if before_playback is not None and not before_playback():
                        await self._cancel_request(identifier)
                        raise SpeechOutputError("tts_reply_expired")
                    await self._send({"command": "play", "id": identifier})
                    self._activity("speaking")
                    radio_event("radio_playback_started")
                    response = await self._read()
                if response.get("id") != identifier or "error" in response:
                    raise SpeechOutputError("tts_generation_or_playback_failed")
                result = SpeechOutputResult.model_validate(response.get("result"))
                if result.language != reply.language or result.played != play_audio:
                    raise SpeechOutputError("tts_protocol_error")
                return result

            try:
                return await asyncio.wait_for(exchange(), self._config.playback_timeout_s)
            except asyncio.CancelledError:
                if sent:
                    await self._cleanup_cancelled(identifier)
                raise
            except TimeoutError as error:
                if sent:
                    await self._cleanup_cancelled(identifier)
                self._report("Speech generation/playback timed out; telemetry continues.")
                raise SpeechOutputError("tts_playback_timeout") from error
            except (OSError, ValueError, SpeechOutputError) as error:
                failure = self._worker_error(error)
                reason = str(failure)
                if self._replaceable(failure):
                    await self._stop()
                    raise failure from error
                if reason in {"tts_protocol_error", "tts_worker_exited"}:
                    self._failed = reason
                    await self._stop()
                if reason != "tts_reply_expired":
                    self._report(
                        f"Speech failed ({reason}); telemetry continues. No voice fallback."
                    )
                raise SpeechOutputError(reason) from error
            finally:
                self._activity("idle")

    async def aclose(self) -> None:
        self._closed = True
        # The owner first closes the radio, which cancels/drains in-flight speech.
        async with self._lock:
            await self._stop()


class ChatterboxAnnouncementEngine:
    """TextToSpeechEngine facade using the session's exact same backend and voice."""

    def __init__(self, backend: ChatterboxSpeechBackend) -> None:
        self.backend = backend
        self._task: asyncio.Task[SpeechOutputResult] | None = None

    async def speak(self, utterance: Utterance, *, play_audio: bool = True) -> PlaybackResult:
        started = datetime.now(UTC)
        language = utterance.generator_metadata.get("language", "en")
        if language not in {"en", "tr"}:
            raise SpeechOutputError("tts_unsupported_language")
        reply = ConversationReply(
            text=utterance.text,
            language=cast(RadioLanguage, language),
            status="answered",
            session_id="automatic",
            source_sequence=0,
            mode="live",
        )
        before_playback = None
        deadline_value = utterance.generator_metadata.get("speech_deadline")
        if deadline_value is not None:
            try:
                if not isinstance(deadline_value, str):
                    raise ValueError("invalid speech deadline")
                deadline = datetime.fromisoformat(deadline_value)
                if deadline.tzinfo is None:
                    raise ValueError("naive speech deadline")
            except ValueError as error:
                raise SpeechOutputError("tts_invalid_deadline") from error

            def before_playback() -> bool:
                return datetime.now(UTC) < deadline

        task = asyncio.create_task(
            self.backend.speak(reply, play_audio=play_audio, before_playback=before_playback)
        )
        self._task = task
        try:
            await task
            status, reason = PlaybackStatus.COMPLETED, None
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            status, reason = PlaybackStatus.CANCELLED, "interrupted"
        except SpeechOutputError as error:
            status = (
                PlaybackStatus.EXPIRED
                if str(error) == "tts_reply_expired"
                else PlaybackStatus.FAILED
            )
            reason = str(error)
        finally:
            if self._task is task:
                self._task = None
        return PlaybackResult(
            intent_id=utterance.intent_id,
            status=status,
            error_code=reason,
            started_at=started,
            finished_at=datetime.now(UTC),
        )

    async def cancel(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def aclose(self) -> None:
        await self.cancel()
        await self.backend.aclose()
