import asyncio
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from race_engineer.stt.radio_cues import RadioCuePlayer, render_radio_cue, render_status_line


def test_packaged_cues_are_distinct_bounded_pcm_and_preserve_original_gain():
    opened = render_radio_cue("open")
    closed = render_radio_cue("close")
    assert len(opened) == round(48_000 * 0.34) * 2
    assert len(closed) == round(48_000 * 0.46) * 2
    assert opened != closed and any(opened) and any(closed)
    original = struct.unpack(f"<{len(opened) // 2}h", opened)
    quieter = render_radio_cue("open", 0.5)
    assert struct.unpack(f"<{len(quieter) // 2}h", quieter) == tuple(
        round(value * 0.5) for value in original
    )
    assert render_radio_cue("open", 0) == bytes(len(opened))
    for invalid in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="volume"):
            render_radio_cue("open", invalid)


def test_error_cue_is_packaged_distinct_and_bounded():
    error = render_radio_cue("error")
    assert len(error) == round(48_000 * 0.46) * 2
    assert error not in {render_radio_cue("open"), render_radio_cue("close")}
    peak = max(abs(value) for value in struct.unpack(f"<{len(error) // 2}h", error))
    # The same 0.23 full-scale ceiling as the push-to-talk cues.
    assert 0 < peak <= round(0.23 * 32767)
    spec = (Path(__file__).parents[1] / "packaging/Pitward.spec").read_text(encoding="utf-8")
    assert "race_engineer/stt/assets/radio-error.wav" in spec


def test_cue_player_uses_selected_output_and_drops_muted_or_disabled_audio(monkeypatch):
    streams = []
    pcm = struct.pack("<h", 2400) * 1920
    monkeypatch.setattr("race_engineer.stt.radio_cues._load_cue_pcm", lambda cue: pcm)

    class Stream:
        def __init__(self, **kwargs):
            self.arguments = kwargs
            self.chunks = []
            streams.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def write(self, data):
            self.chunks.append(data)
            return False

    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._sounddevice",
        lambda: SimpleNamespace(RawOutputStream=Stream),
    )
    muted = [False]

    async def run():
        player = RadioCuePlayer(output_device=7, volume=0.5, muted=lambda: muted[0])
        assert await player.play("open")
        muted[0] = True
        assert not await player.play("close")
        assert not await RadioCuePlayer(volume=0).play("open")
        assert not await RadioCuePlayer(enabled=False).play("open")

    asyncio.run(run())
    assert len(streams) == 1
    assert streams[0].arguments["device"] == 7
    assert streams[0].arguments["samplerate"] == 48_000
    assert streams[0].arguments["channels"] == 1
    assert streams[0].closed
    assert b"".join(streams[0].chunks) == struct.pack("<h", 1200) * 1920


def test_cue_failure_is_logged_once_and_does_not_break_capture(monkeypatch, caplog):
    attempts = []
    monkeypatch.setattr("race_engineer.stt.radio_cues._load_cue_pcm", lambda cue: b"\0\0")

    def unavailable():
        attempts.append(True)
        raise OSError("output unavailable")

    monkeypatch.setattr("race_engineer.stt.radio_cues._sounddevice", unavailable)

    async def run():
        player = RadioCuePlayer()
        assert not await player.play("open")
        assert not await player.play("close")

    asyncio.run(run())
    assert len(attempts) == 1
    assert [record.event for record in caplog.records] == ["radio_cue_unavailable"]


def test_cancelling_cue_aborts_and_joins_own_stream_before_returning(monkeypatch):
    writing = threading.Event()
    finish_write = threading.Event()
    events = []
    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._load_cue_pcm", lambda cue: b"\0\0" * 48_000
    )

    class Stream:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            events.append("started")
            return self

        def __exit__(self, *args):
            events.append("closed")

        def write(self, data):
            events.append("write")
            writing.set()
            assert finish_write.wait(timeout=2)
            return False

        def abort(self):
            events.append("aborted")

    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._sounddevice",
        lambda: SimpleNamespace(RawOutputStream=Stream),
    )

    async def run():
        task = asyncio.create_task(RadioCuePlayer().play("open"))
        assert await asyncio.to_thread(writing.wait, 1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert events == ["started", "write"]
        finish_write.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events == ["started", "write", "aborted", "closed"]

    asyncio.run(run())


def test_muting_during_playback_aborts_remaining_cue(monkeypatch):
    muted = [False]
    events = []
    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._load_cue_pcm", lambda cue: b"\0\0" * 1920
    )

    class Stream:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("closed")

        def write(self, data):
            events.append("write")
            muted[0] = True
            return False

        def abort(self):
            events.append("aborted")

    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._sounddevice",
        lambda: SimpleNamespace(RawOutputStream=Stream),
    )
    assert not asyncio.run(RadioCuePlayer(muted=lambda: muted[0]).play("open"))
    assert events == ["write", "aborted", "closed"]


def test_live_capture_keeps_radio_claimed_through_both_cues():
    from race_engineer.application.live_conversation import _capture
    from race_engineer.core.speech_input import AudioClip, SpeechInputError
    from race_engineer.tts.live_radio import LiveRadio

    events = []
    clip = AudioClip(b"\0\0" * 1600)

    class Microphone:
        async def next_clip(self, *, before_capture, after_stream_started, after_capture):
            before_capture()
            events.append("input_started")
            await after_stream_started()
            events.extend(("recording", "input_stopped"))
            await after_capture()
            return clip

    async def run():
        radio = LiveRadio(None)
        radio.reset(7)

        class Cues:
            async def play(self, cue):
                with pytest.raises(SpeechInputError, match="radio_busy"):
                    radio.claim_capture()
                events.append(cue)
                return True

        audio, epoch = await _capture(
            Microphone(), SimpleNamespace(epoch=7, available=True), radio, cues=Cues()
        )
        assert audio is clip and epoch == 7
        # Once both cues and input cleanup finish, the next user can claim the radio.
        radio.claim_capture()
        radio.release_capture()
        await radio.aclose()

    asyncio.run(run())
    assert events == ["input_started", "open", "recording", "input_stopped", "close"]


def test_status_lines_play_at_the_speech_volume_and_a_missing_one_changes_nothing(monkeypatch):
    streams = []
    speech = struct.pack("<h", 10_000) * 4800
    recorded = {"status-cant-get-en.wav": speech}
    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._load_status_pcm", lambda name: recorded.get(name)
    )

    class Stream:
        def __init__(self, **kwargs):
            self.chunks = []
            streams.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write(self, data):
            self.chunks.append(data)
            return False

    monkeypatch.setattr(
        "race_engineer.stt.radio_cues._sounddevice",
        lambda: SimpleNamespace(RawOutputStream=Stream),
    )
    assert render_status_line("say_again", "tr") is None

    async def run():
        player = RadioCuePlayer(volume=0.8)
        assert not player.has_status_line("say_again", "tr")
        assert not await player.play_status_line("say_again", "tr")
        assert player.has_status_line("cant_get", "en")
        assert await player.play_status_line("cant_get", "en")

    asyncio.run(run())
    assert len(streams) == 1
    assert b"".join(streams[0].chunks) == struct.pack("<h", 8000) * 4800
