"""Packaged, bounded radio cues for push-to-talk capture boundaries."""

import asyncio
import importlib
import importlib.resources
import io
import logging
import math
import sys
import threading
import wave
from array import array
from collections.abc import Callable
from functools import cache
from typing import Any, Literal

from race_engineer.conversation.status_lines import StatusLine, status_asset
from race_engineer.core.conversation import RadioLanguage

# "error": the engineer has no voice to answer with.
RadioCue = Literal["open", "close", "error"]

_LOGGER = logging.getLogger(__name__)
_SAMPLE_RATE_HZ = 48_000
_CHUNK_BYTES = _SAMPLE_RATE_HZ // 50 * 2  # Check cancellation between 20 ms writes.
_STATUS_MAX_S = 5
_CUE_ASSETS: dict[RadioCue, str] = {
    "open": "radio-open.wav",
    "close": "radio-close.wav",
    "error": "radio-error.wav",
}


def _sounddevice() -> Any:
    return importlib.import_module("sounddevice")


def _read_pcm(data: bytes, max_s: float) -> bytes:
    with wave.open(io.BytesIO(data), "rb") as stream:
        if (
            stream.getnchannels() != 1
            or stream.getsampwidth() != 2
            or stream.getframerate() != _SAMPLE_RATE_HZ
            or stream.getcomptype() != "NONE"
            or not 0 < stream.getnframes() <= _SAMPLE_RATE_HZ * max_s
        ):
            raise ValueError("invalid packaged radio cue format or duration")
        pcm = stream.readframes(stream.getnframes())
        if len(pcm) != stream.getnframes() * 2:
            raise ValueError("truncated packaged radio cue")
        return pcm


def _asset(name: str) -> Any:
    return importlib.resources.files("race_engineer.stt").joinpath("assets", name)


@cache
def _load_cue_pcm(cue: RadioCue) -> bytes:
    return _read_pcm(_asset(_CUE_ASSETS[cue]).read_bytes(), 1)


@cache
def _load_status_pcm(name: str) -> bytes | None:
    asset = _asset(name)
    return _read_pcm(asset.read_bytes(), _STATUS_MAX_S) if asset.is_file() else None


def render_radio_cue(cue: RadioCue, volume: float = 1.0) -> bytes:
    """Read a packaged mono PCM16 cue, preserving its original gain."""
    return _scaled(_load_cue_pcm(cue), volume)


def render_status_line(
    line: StatusLine, language: RadioLanguage, volume: float = 1.0
) -> bytes | None:
    """A pre-rendered status line at the speech volume, or None if it isn't packaged."""
    pcm = _load_status_pcm(status_asset(line, language))
    return None if pcm is None else _scaled(pcm, volume)


def _scaled(pcm: bytes, volume: float) -> bytes:
    if not math.isfinite(volume) or not 0 <= volume <= 1:
        raise ValueError("radio cue volume must be between zero and one")
    values = array("h", pcm)
    if sys.byteorder != "little":
        values.byteswap()
    scaled = array("h", (round(value * volume) for value in values))
    if sys.byteorder != "little":
        scaled.byteswap()
    return scaled.tobytes()


class RadioCuePlayer:
    """Best-effort dedicated output; cancellation closes it before returning."""

    def __init__(
        self,
        *,
        output_device: int | None = None,
        volume: float = 0.8,
        muted: Callable[[], bool] = lambda: False,
        enabled: bool = True,
    ) -> None:
        if not math.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError("radio cue volume must be between zero and one")
        self._output_device = output_device
        self._volume = volume
        self._muted = muted
        self._enabled = enabled
        self._available = True
        self._lock = asyncio.Lock()

    def _play_blocking(self, pcm: bytes, cancelled: threading.Event) -> bool:
        if cancelled.is_set() or self._muted():
            return False
        sd = _sounddevice()
        with sd.RawOutputStream(
            samplerate=_SAMPLE_RATE_HZ,
            channels=1,
            dtype="int16",
            device=self._output_device,
            blocksize=_SAMPLE_RATE_HZ // 50,
            latency="low",
        ) as stream:
            for offset in range(0, len(pcm), _CHUNK_BYTES):
                if cancelled.is_set() or self._muted():
                    stream.abort()
                    return False
                if stream.write(pcm[offset : offset + _CHUNK_BYTES]):
                    raise RuntimeError("radio_cue_output_underflow")
            if cancelled.is_set() or self._muted():
                stream.abort()
                return False
        return True

    def _report_failure(self, error: Exception) -> None:
        self._available = False
        _LOGGER.warning(
            "Radio cue playback unavailable; push-to-talk remains active.",
            extra={"event": "radio_cue_unavailable", "reason": type(error).__name__},
        )

    async def play(self, cue: RadioCue) -> bool:
        return await self._play(lambda: render_radio_cue(cue, self._volume))

    def has_status_line(self, line: StatusLine, language: RadioLanguage) -> bool:
        return render_status_line(line, language) is not None

    async def play_status_line(self, line: StatusLine, language: RadioLanguage) -> bool:
        """Play a pre-rendered status line; False if it isn't packaged or can't play."""
        if not self.has_status_line(line, language):
            return False
        return await self._play(
            lambda: render_status_line(line, language, self._volume) or b""
        )

    async def _play(self, render: Callable[[], bytes]) -> bool:
        if not self._enabled or not self._available or not self._volume or self._muted():
            return False
        async with self._lock:
            if not self._available or self._muted():
                return False
            cancelled = threading.Event()
            worker = asyncio.create_task(
                asyncio.to_thread(lambda: self._play_blocking(render(), cancelled))
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled.set()
                # The radio cannot release capture while a cancelled worker still plays.
                # Further cancellation requests must not detach the output thread either.
                while not worker.done():
                    try:
                        await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                try:
                    worker.result()
                except Exception as error:
                    self._report_failure(error)
                raise
            except Exception as error:
                self._report_failure(error)
                return False
