"""Qt-free runtime for the panel, using the existing live radio pipeline."""

import asyncio
import logging
import math
import struct
from collections.abc import Awaitable
from pathlib import Path
from typing import Any

from race_engineer import vram
from race_engineer.application.control import LiveControl
from race_engineer.application.live_conversation import voice_iracing
from race_engineer.config import AppConfig
from race_engineer.conversation.runtime import ConversationServer as LocalConversationServer
from race_engineer.core.conversation import ConversationReply, RadioLanguage
from race_engineer.installation import Installation
from race_engineer.memory import CommunicationPreferences
from race_engineer.model_migrations import retire_loaded_model
from race_engineer.stt.capture import _sounddevice
from race_engineer.tts.chatterbox import ChatterboxSpeechBackend
from race_engineer.ui.settings import PanelSettings


class ConversationServer(LocalConversationServer):
    """Panel-compatible wrapper around the shared local server lifecycle."""

    def __init__(self, root: Path, config: AppConfig, control: LiveControl) -> None:
        super().__init__(root, config.conversation, notify=control.emit)


async def run_engineer(
    root: Path,
    config_path: Path,
    config: AppConfig,
    settings: PanelSettings,
    preferences: CommunicationPreferences,
    control: LiveControl,
) -> None:
    server = ConversationServer(root, config, control)
    try:
        await run_until_stopped(server.start(), control)
        if control.stop.is_set():
            return
        if server.process is not None and server.effective is not None:
            cleanup = await asyncio.to_thread(
                retire_loaded_model, Installation.discover(cwd=root), config.conversation,
                server.effective.model_path, cancelled=control.stop.is_set,
            )
            if cleanup.removed:
                control.emit("notice", "Ministral is ready. Removed the obsolete managed model.")
            elif cleanup.status == "deferred":
                control.emit("notice", "Old model cleanup was deferred. See the application log.")
        if control.stop.is_set():
            return
        control.emit("phase", "loading_speech")
        await voice_iracing(
            config_path,
            app_config=settings.apply(config, preferences),
            control=control,
            reply_language=(
                None if preferences.reply_language == "auto" else preferences.reply_language
            ),
            persist_history=True,
            history_database_path=(
                config.paths.database_path
                if config.paths.database_path.is_absolute()
                else root / config.paths.database_path
            ),
            model_server=server,
        )
    finally:
        await server.aclose()


async def test_voice(
    config: AppConfig,
    settings: PanelSettings,
    preferences: CommunicationPreferences,
    control: LiveControl,
) -> None:
    language: RadioLanguage = "tr" if preferences.reply_language == "tr" else "en"
    speaker = ChatterboxSpeechBackend(
        settings.apply(config, preferences).tts,
        notice=lambda message: control.emit("notice", message),
        activity=lambda value: control.emit("speech", value),
        fits_gpu=vram.speech_fits,
    )
    try:
        control.emit("phase", "testing_voice")
        await speaker.start()
        await speaker.speak(
            ConversationReply(
                language=language,
                text="Telsiz kontrolü. Seni duyuyorum."
                if language == "tr"
                else "Radio check. Your race engineer is ready.",
                status="answered",
                session_id="radio-check",
                source_sequence=0,
                mode="live",
            )
        )
        warning = " CPU may miss racing deadlines." if speaker.effective_device == "cpu" else ""
        control.emit(
            "notice", "Voice test finished. All speech uses this Chatterbox voice/output." + warning
        )
    finally:
        await speaker.aclose()


async def test_microphone(settings: PanelSettings, control: LiveControl) -> None:
    """Explicit user-initiated test; compute level only, never persist samples."""
    sd = _sounddevice()
    peak = [0.0]
    callbacks, input_frames = [0], [0]
    callback_error: list[str | None] = [None]

    def level(data: Any, frames: int, times: object, status: object) -> None:
        del times, status
        callbacks[0] += 1
        input_frames[0] += frames
        try:
            raw = bytes(data)
            samples = [sample[0] / 32768 for sample in struct.iter_unpack("<h", raw)]
            if samples:
                peak[0] = max(peak[0], math.sqrt(sum(x * x for x in samples) / len(samples)))
        except Exception as error:
            callback_error[0] = type(error).__name__

    control.emit("phase", "testing_mic")
    # PortAudio callbacks run separately; the stream is always closed on cancellation.
    with sd.RawInputStream(
        samplerate=16000,
        channels=1,
        dtype="int16",
        device=settings.input_device,
        callback=level,
    ) as stream:
        await asyncio.sleep(3)
    db = 20 * math.log10(max(peak[0], 1e-6))
    logging.getLogger(__name__).info(
        "microphone test finished",
        extra={
            "event": "microphone_test_finished",
            "input_device": settings.input_device,
            "resolved_input_device": getattr(stream, "device", None),
            "callback_count": callbacks[0], "input_frames": input_frames[0],
            "callback_error_type": callback_error[0], "peak_dbfs": round(db, 1),
        },
    )
    if callback_error[0]:
        message = "Microphone callback failed. Check the local log and your selected input device."
    elif not callbacks[0]:
        message = "No microphone audio frames arrived. Select your microphone explicitly and retry."
    else:
        message = f"Microphone peak: {db:.0f} dBFS. "
        message += "Signal detected." if db > -42 else "Very quiet; check your input device."
    control.emit("notice", message)


async def run_until_stopped(job: Awaitable[None], control: LiveControl) -> None:
    """Stop works during model startup, tests, capture, inference and playback."""
    task = asyncio.ensure_future(job)
    try:
        while not task.done() and not control.stop.is_set():
            await asyncio.sleep(0.05)
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            if not control.stop.is_set():
                raise
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
