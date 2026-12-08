"""Every push-to-talk press ends with something the driver hears (phase 2)."""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from test_live_conversation import context
from test_live_radio import submit
from test_speech_playback_queue import RecordingEngine
from test_stt_audio import tone

from race_engineer.application.control import LiveControl
from race_engineer.application.live_conversation import live_dialogue
from race_engineer.config import AppConfig, SttConfig
from race_engineer.conversation.live import LiveRaceState
from race_engineer.core.speech_input import SpeechInputError, Transcription
from race_engineer.core.speech_output import SpeechOutputError, SpeechOutputResult
from race_engineer.intelligence.grounding import GroundingError
from race_engineer.intelligence.local_model import LocalIntelligenceError
from race_engineer.tts.live_radio import LiveRadio

LIVE = "race_engineer.application.live_conversation."


class Microphone:
    """One press, then the session ends. `failure` is raised after the press starts."""

    failure: SpeechInputError | None = None

    def __init__(self, config, **_):
        self.clips = iter((tone(), None))

    async def next_clip(self, *, before_capture, **_):
        clip = next(self.clips)
        if clip is not None:
            before_capture()
            if Microphone.failure is not None:
                raise Microphone.failure
        return clip

    async def aclose(self):
        pass


class Recognizer:
    def __init__(self, status="transcribed", language="en"):
        self.status, self.language = status, language

    async def start(self):
        pass

    async def transcribe(self, audio):
        if self.status != "transcribed":
            return Transcription(status=self.status, reason="no_speech", audio_duration_s=1)
        return Transcription(
            status="transcribed", text="Position?", language=self.language, audio_duration_s=1
        )


class Engineer:
    """Stands in for the dialogue model; `behaviour` picks how the turn goes."""

    def __init__(self, state, behaviour):
        self.state, self.behaviour = state, behaviour
        self.used_fact_fallback = behaviour == "fact_fallback"

    async def prepare(self, turn):
        if self.behaviour == "model_failed":
            raise LocalIntelligenceError("model_reply_rejected")
        if self.behaviour == "telemetry_lost":
            self.state.invalidate()
        return turn

    async def ground(self, turn):
        if self.behaviour == "ground_failed":
            raise GroundingError("evidence_changed")
        return SimpleNamespace(
            action="silence" if self.behaviour == "silence" else "speak",
            text="Fifth." if turn.reply_language == "en" else "Beşinci.",
            language=turn.reply_language,
            evidence_ids=(),
            source_sequence=turn_sequence(self.state),
            session_id=turn.session_id,
        )


def turn_sequence(state):
    return state.snapshot().context.frame.sequence


class Speaker:
    """Records what was spoken. An answer can be made to expire before playback."""

    def __init__(self, *, expire_answer=False):
        self.expire_answer = expire_answer
        self.heard: list[str] = []

    async def start(self):
        pass

    async def speak(self, reply, *, before_playback=None, preparation_timeout_s=None, **_):
        if self.expire_answer and reply.session_id != "radio-status":
            raise SpeechOutputError("tts_reply_expired")
        self.heard.append(reply.text)
        return SpeechOutputResult(
            language=reply.language, played=True, audio_duration_s=1, synthesis_ms=1,
            playback_ms=1,
        )


class Cues:
    """The cue player; `recorded` lists the status lines it has pre-rendered."""

    def __init__(self, recorded=()):
        self.recorded = set(recorded)
        self.played: list[str] = []

    async def play(self, cue):
        self.played.append(cue)
        return True

    def has_status_line(self, line, language):
        return (line, language) in self.recorded

    async def play_status_line(self, line, language):
        self.played.append(f"{line}:{language}")
        return True


def run_turn(monkeypatch, *, behaviour="answer", recognizer=None, speaker=None, cues=None,
             reply_language=None, control=None):
    monkeypatch.setattr(LIVE + "PushToTalkMicrophone", Microphone)
    state = LiveRaceState(3)
    state.update(context())

    async def run():
        radio = LiveRadio(None)
        try:
            await live_dialogue(
                AppConfig(), SttConfig(), state, radio, recognizer or Recognizer(), speaker,
                reply_language, control, Engineer(state, behaviour), cues,
            )
        finally:
            await radio.aclose()

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.fixture(autouse=True)
def one_clean_press():
    Microphone.failure = None
    yield
    Microphone.failure = None


@pytest.mark.parametrize(
    ("case", "heard"),
    [
        ("answered", ["Fifth."]),
        ("no_clear_speech", ["Say again?"]),
        ("model_failed", ["Can't get that one, ask again."]),
        ("ground_failed", ["Can't get that one, ask again."]),
        ("silence", ["Can't get that one, ask again."]),
        ("telemetry_lost", ["Lost telemetry, ask again."]),
        ("reply_expired", ["Missed that one, ask again."]),
        ("ptt_released_early", ["Say again?"]),
        ("turkish", ["Anlamadım, tekrar sor."]),
    ],
)
def test_every_press_ends_with_something_the_driver_hears(monkeypatch, caplog, case, heard):
    speaker = Speaker(expire_answer=case == "reply_expired")
    options = {
        "no_clear_speech": {"recognizer": Recognizer(status="no_speech")},
        "turkish": {"recognizer": Recognizer(language="tr"), "behaviour": "model_failed"},
    }.get(case, {})
    if case in {"model_failed", "ground_failed", "silence", "telemetry_lost"}:
        options["behaviour"] = case
    if case == "ptt_released_early":
        Microphone.failure = SpeechInputError("ptt_released_before_recording")
    with caplog.at_level(logging.INFO):
        run_turn(monkeypatch, speaker=speaker, cues=Cues(), **options)
    assert speaker.heard == heard
    outcome = next(r for r in caplog.records if getattr(r, "event", "") == "radio_turn_outcome")
    assert outcome.final == ("answered" if case == "answered" else "status")


def test_without_a_voice_the_press_ends_with_a_cue(monkeypatch, caplog):
    cues = Cues()
    with caplog.at_level(logging.INFO):
        run_turn(monkeypatch, behaviour="model_failed", speaker=None, cues=cues)
    assert cues.played == ["error"]
    outcome = next(r for r in caplog.records if getattr(r, "event", "") == "radio_turn_outcome")
    assert (outcome.final, outcome.status_line) == ("cue", "cant_get")


def test_a_status_line_that_cannot_play_falls_back_to_the_cue(monkeypatch):
    class Broken(Speaker):
        async def speak(self, reply, **_):
            raise SpeechOutputError("tts_worker_exited")

    cues = Cues()
    run_turn(monkeypatch, behaviour="model_failed", speaker=Broken(), cues=cues)
    assert cues.played == ["error"]


def test_a_muted_radio_stays_silent(monkeypatch):
    control = LiveControl()
    control.muted.set()
    speaker, cues = Speaker(), Cues()
    run_turn(monkeypatch, behaviour="model_failed", speaker=speaker, cues=cues, control=control)
    assert speaker.heard == [] and cues.played == []


def test_a_busy_radio_adds_nothing(monkeypatch):
    Microphone.failure = SpeechInputError("radio_busy_release_and_retry")
    speaker, cues = Speaker(), Cues()
    run_turn(monkeypatch, speaker=speaker, cues=cues)
    assert speaker.heard == [] and cues.played == []


def test_a_critical_call_during_the_question_is_followed_by_go_ahead_again(monkeypatch):
    async def run():
        state = LiveRaceState(3)
        state.update(context())
        listening = asyncio.Event()
        order: list[str] = []
        speaker = Speaker()

        class Engine(RecordingEngine):
            async def speak(self, utterance):
                order.append("critical")
                return await super().speak(utterance)

        class Interrupted(Microphone):
            def __init__(self, config, **_):
                self.first = True

            async def next_clip(self, *, before_capture, **_):
                if self.first:
                    self.first = False
                    before_capture()
                    listening.set()
                    await asyncio.Event().wait()
                while not speaker.heard:
                    await asyncio.sleep(0.01)
                return None

        class Recorder(Speaker):
            async def speak(self, reply, **kwargs):
                order.append("status")
                return await super().speak(reply, **kwargs)

        speaker = Recorder()
        monkeypatch.setattr(LIVE + "PushToTalkMicrophone", Interrupted)
        radio = LiveRadio(Engine())
        dialogue = asyncio.create_task(
            live_dialogue(
                AppConfig(), SttConfig(), state, radio, Recognizer(), speaker, None, None,
                Engineer(state, "answer"), Cues(),
            )
        )
        await listening.wait()
        await submit(radio, "critical", 100)
        await dialogue
        await radio.aclose()
        assert order == ["critical", "status"]
        assert speaker.heard == ["Go ahead again."]

    asyncio.run(asyncio.wait_for(run(), 2))


def test_a_recorded_status_line_plays_without_the_voice(monkeypatch):
    speaker, cues = Speaker(), Cues(recorded={("cant_get", "en")})
    run_turn(monkeypatch, behaviour="model_failed", speaker=speaker, cues=cues)
    assert cues.played == ["cant_get:en"] and speaker.heard == []


def test_a_recorded_status_line_still_plays_when_the_voice_is_down(monkeypatch):
    cues = Cues(recorded={("lost_telemetry", "en")})
    run_turn(monkeypatch, behaviour="telemetry_lost", speaker=None, cues=cues)
    assert cues.played == ["lost_telemetry:en"]


def test_a_plain_fact_fallback_is_logged_as_its_own_outcome(monkeypatch, caplog):
    speaker = Speaker()
    with caplog.at_level(logging.INFO):
        run_turn(monkeypatch, behaviour="fact_fallback", speaker=speaker, cues=Cues())
    assert speaker.heard == ["Fifth."]
    outcome = next(r for r in caplog.records if getattr(r, "event", "") == "radio_turn_outcome")
    assert outcome.final == "fallback"
