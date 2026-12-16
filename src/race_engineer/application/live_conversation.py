"""One live session: telemetry/policy, push-to-talk conversation, and coordinated radio."""

import asyncio
import logging
import time
import uuid
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from race_engineer import vram
from race_engineer.application.control import LiveControl
from race_engineer.config import AppConfig, SttConfig, TtsConfig, load_config
from race_engineer.conversation.factory import conversation_planner
from race_engineer.conversation.live import LiveRaceState, LiveTelemetryUnavailable
from race_engineer.conversation.runtime import ConversationServer
from race_engineer.conversation.session import ConversationSession
from race_engineer.conversation.status_lines import STATUS_LINES, StatusLine
from race_engineer.core.contracts import PlaybackResult, RaceContext, SpeechIntent, Utterance
from race_engineer.core.conversation import ConversationReply, RadioLanguage
from race_engineer.core.enums import PlaybackStatus
from race_engineer.core.intelligence import DriverTurn
from race_engineer.core.interfaces import ConversationSpeaker, SpeechRecognizer
from race_engineer.core.speech_input import AudioClip, SpeechInputError
from race_engineer.core.speech_output import SpeechOutputError
from race_engineer.intelligence.context_engine import ContextEngineerError
from race_engineer.intelligence.factory import live_intelligence
from race_engineer.intelligence.grounding import GroundingError
from race_engineer.intelligence.local_model import LocalIntelligenceError
from race_engineer.intelligence.orchestrator import (
    EngineerOrchestrator,
    IntelligenceBoundaryError,
    PreparedEngineerResponse,
)
from race_engineer.intelligence.telemetry_memory import (
    BoundedTelemetryMemory,
    TelemetryMemoryError,
)
from race_engineer.memory import DurableHistory
from race_engineer.observability import configure_logging
from race_engineer.radio_diagnostics import (
    RadioTrace,
    error_code,
    radio_capture_scope,
    radio_event,
    radio_stage,
)
from race_engineer.stt.buttons import binding_label, legacy_binding
from race_engineer.stt.capture import PushToTalkMicrophone
from race_engineer.stt.qwen import QwenSpeechRecognizer
from race_engineer.stt.radio_cues import RadioCuePlayer
from race_engineer.tts.chatterbox import ChatterboxAnnouncementEngine, ChatterboxSpeechBackend
from race_engineer.tts.live_radio import LiveRadio

_LOGGER = logging.getLogger(__name__)
# A status line that can't start within this time is dropped for the error cue.
_STATUS_TTL_S = 10.0


class ReplyTimeLimit(Exception):
    """The answer took longer than the reply budget allows."""


async def _within_budget[T](
    work: Awaitable[T], stand_by_s: float, limit_s: float, stand_by: Callable[[], None]
) -> T:
    """Await `work`, calling `stand_by` once it's slow and giving up at `limit_s`."""
    task = asyncio.ensure_future(work)
    try:
        done, _ = await asyncio.wait({task}, timeout=stand_by_s)
        if not done:
            stand_by()
            done, _ = await asyncio.wait({task}, timeout=limit_s - stand_by_s)
        if not done:
            raise ReplyTimeLimit()
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class LiveBridge:
    def __init__(
        self,
        state: LiveRaceState,
        radio: LiveRadio,
        control: LiveControl | None = None,
        result_sink: Callable[[PlaybackResult], None] | None = None,
        telemetry_memory: BoundedTelemetryMemory | None = None,
    ) -> None:
        self.state = state
        self.radio = radio
        self.control = control
        self.result_sink = result_sink
        self.telemetry_memory = telemetry_memory
        self._reported_available = False

    def _report_availability(self) -> None:
        available = self.available
        if available != self._reported_available:
            self._reported_available = available
            if self.control:
                self.control.emit("telemetry", "ready" if available else "unavailable")

    @property
    def available(self) -> bool:
        return self.state.available

    def availability_changed(self, available: bool) -> None:
        if not available:
            epoch = self.state.epoch
            self.state.invalidate()
            if epoch != self.state.epoch:
                if self.telemetry_memory is not None:
                    self.telemetry_memory.clear()
                self.radio.reset(self.state.epoch)
                print(
                    "Live telemetry unavailable; old answers and pending calls discarded.",
                    flush=True,
                )
        self._report_availability()

    def update(self, context: RaceContext) -> None:
        available, epoch = self.available, self.state.epoch
        self.state.update(context)
        if self.telemetry_memory is not None:
            if self.state.epoch != epoch:
                self.telemetry_memory.clear()
            if self.state.available:
                try:
                    self.telemetry_memory.update(context)
                except TelemetryMemoryError as error:
                    self.telemetry_memory.clear()
                    _LOGGER.warning(
                        "intelligence telemetry memory reset; strict policy continues",
                        extra={
                            "event": "intelligence_memory_reset",
                            "reason": str(error),
                            "session_id": context.frame.session_id,
                            "source_sequence": context.frame.sequence,
                        },
                    )
        if self.state.epoch != epoch or not available:
            self.radio.reset(self.state.epoch)
            if self.available:
                print(
                    f"LIVE iRacing session {context.frame.session_id}; telemetry ready.", flush=True
                )
        self._report_availability()

    async def submit(self, intent: SpeechIntent, utterance: Utterance) -> bool:
        if not self.available:
            if self.result_sink is not None:
                try:
                    self.result_sink(
                        PlaybackResult(
                            intent_id=intent.intent_id,
                            status=PlaybackStatus.CANCELLED,
                            finished_at=datetime.now(UTC),
                            error_code="telemetry_unavailable",
                        )
                    )
                except Exception as error:
                    _LOGGER.warning(
                        "radio result sink failed; live telemetry will continue",
                        extra={
                            "event": "live_bridge_result_sink_failed",
                            "intent_id": intent.intent_id,
                            "reason": type(error).__name__,
                        },
                    )
            return False
        return await self.radio.submit(intent, utterance, self.state.epoch)

    async def watch_freshness(self) -> None:
        while True:
            if not self.available:
                self.availability_changed(False)
            await asyncio.sleep(0.1)


async def _capture(
    microphone: PushToTalkMicrophone,
    state: LiveRaceState,
    radio: LiveRadio,
    control: LiveControl | None = None,
    cues: RadioCuePlayer | None = None,
) -> tuple[AudioClip | None, int]:
    epoch = state.epoch

    def claim() -> None:
        nonlocal epoch
        if not state.available:
            raise SpeechInputError("live_telemetry_unavailable")
        radio.claim_capture()
        epoch = state.epoch
        radio_capture_scope(epoch)
        radio_event("radio_capture_started", generation=epoch)
        if control and cues is None:
            control.emit("phase", "listening")

    async def opened() -> None:
        assert cues is not None
        await cues.play("open")
        if control:
            control.emit("phase", "listening")

    try:
        if cues is not None:
            return (
                await microphone.next_clip(
                    before_capture=claim,
                    after_stream_started=opened,
                    after_capture=lambda: cues.play("close"),
                ),
                epoch,
            )
        return await microphone.next_clip(before_capture=claim), epoch
    finally:
        # next_clip's finally has already stopped the physical microphone stream.
        radio.release_capture()


def session_summary(finals: Counter[str]) -> dict[str, int | float]:
    """Counts and rates of how presses ended. Muted presses aren't questions."""
    questions = sum(count for final, count in finals.items() if final != "muted")
    rate = (lambda count: round(count / questions, 3)) if questions else (lambda _: 0.0)
    return {
        "questions": questions,
        **{final: finals[final] for final in ("answered", "fallback", "status", "cue", "muted")},
        "silent": finals["none"],
        "silence_rate": rate(finals["none"]),
        "fallback_rate": rate(finals["fallback"]),
        "status_rate": rate(finals["status"] + finals["cue"]),
    }


async def live_dialogue(
    config: AppConfig,
    stt: SttConfig,
    state: LiveRaceState,
    radio: LiveRadio,
    recognizer: SpeechRecognizer,
    speaker: ConversationSpeaker | None,
    reply_language: RadioLanguage | None,
    control: LiveControl | None = None,
    intelligence: EngineerOrchestrator | None = None,
    cues: RadioCuePlayer | None = None,
    compute: Callable[[], str] = lambda: "cpu",
) -> None:
    session = (
        ConversationSession(
            conversation_planner(config.conversation),
            state.snapshot,
            config.conversation,
            generation=lambda: state.epoch,
        )
        if intelligence is None
        else None
    )
    recent_dialogue: deque[str] = deque(maxlen=config.conversation.history_entry_limit)
    history_epoch = state.epoch
    turn_sequence = 0

    async def say_status(
        line: StatusLine, language: RadioLanguage, *, recorded_only: bool = False
    ) -> str:
        """Play a status line, or the error cue when no voice can; return what was heard.

        `recorded_only` plays only a recording: an interim line mustn't hold up the voice.
        """
        # The radio's own epoch: a status line belongs to no telemetry session.
        recordings = cues
        if recordings is not None and recordings.has_status_line(line, language):
            played = False

            async def play_recording() -> None:
                nonlocal played
                played = await recordings.play_status_line(line, language)

            completed = await radio.answer(play_recording, radio.epoch, _STATUS_TTL_S)
            if completed == "completed" and played:
                return "status"
        voice = speaker
        if recorded_only:
            return "none"
        if voice is not None:
            status = ConversationReply(
                language=language,
                text=STATUS_LINES[line][language],
                status="unavailable",
                session_id="radio-status",
                source_sequence=0,
                mode="live",
            )
            spoken = False

            async def play() -> None:
                nonlocal spoken
                spoken = (await voice.speak(status)).played

            if await radio.answer(play, radio.epoch, _STATUS_TTL_S) == "completed" and spoken:
                return "status"
        if cues is not None and await cues.play("error"):
            return "cue"
        return "none"
    microphone: PushToTalkMicrophone | None = None
    run_id = uuid.uuid4().hex
    session_outcome = "completed"
    session_reason: str | None = None
    # Final outcome of every press: answered, fallback, status, cue, muted or none.
    finals: Counter[str] = Counter()
    _LOGGER.info(
        "live radio diagnostics started",
        extra={
            "event": "radio_session_started",
            "run_id": run_id,
            "record_radio_text": config.privacy.record_radio_text,
            "record_raw_telemetry": config.privacy.record_raw_telemetry,
            "model": config.conversation.model,
            "model_timeout_s": config.conversation.timeout_s,
            "context_planner": config.conversation.context_planner,
            "reply_delivery_timeout_s": config.conversation.reply_delivery_timeout_s,
            "stt_timeout_s": stt.timeout_s,
            "stt_threads": stt.threads,
            "min_capture_s": stt.min_capture_s,
            "silence_threshold_dbfs": stt.silence_threshold_dbfs,
            "reply_voice_enabled": speaker is not None,
            "tts_model_variant": config.tts.model_variant,
        },
    )
    try:
        print("Loading local speech models. Telemetry continues independently.", flush=True)
        model_started = time.perf_counter()
        _LOGGER.info("loading ASR runtime", extra={"event": "radio_asr_loading", "run_id": run_id})
        await recognizer.start()
        _LOGGER.info(
            "ASR runtime ready",
            extra={
                "event": "radio_asr_ready",
                "run_id": run_id,
                "duration_ms": round((time.perf_counter() - model_started) * 1000, 3),
            },
        )
        if speaker is not None:
            try:
                await speaker.start()
            except SpeechOutputError as error:
                _LOGGER.warning(
                    "reply voice unavailable",
                    extra={
                        "event": "radio_reply_voice_unavailable",
                        "run_id": run_id,
                        "reason": error_code(error),
                    },
                )
                print(f"All speech unavailable: {error}; telemetry/text replies remain enabled.")
                speaker = None
                if control:
                    recovery = (
                        "Update or reinstall Pitward."
                        if config.tts.worker_path
                        else "Run the Chatterbox setup."
                    )
                    control.emit(
                        "notice",
                        f"Speech unavailable ({error_code(error)}). {recovery} "
                        "No old voice fallback.",
                    )
        microphone = (
            PushToTalkMicrophone(stt, exit_on_escape=False)
            if control
            else PushToTalkMicrophone(stt)
        )
        if control:
            control.emit("models", "ready" if speaker is not None else "no_reply_voice")
        print(
            f"Radio ready. Hold {binding_label(stt)} when telemetry is ready; ESC or Ctrl+C exits."
        )
        print("Critical calls interrupt speech/capture. Release the key and ask again afterwards.")
        while True:
            if history_epoch != state.epoch:
                recent_dialogue.clear()
                history_epoch = state.epoch
            if control:
                control.emit("phase", "ready")
            trace = RadioTrace(
                run_id,
                uuid.uuid4().hex,
                record_text=config.privacy.record_radio_text,
                record_values=config.privacy.record_raw_telemetry,
                scope={"generation": state.epoch},
            )
            trace_token = trace.activate()
            trace.event("radio_ready")
            # Every press ends with something the driver hears: the answer, or else a
            # status line or cue played in the finally block below.
            pressed = heard = ending = False
            stand_by: asyncio.Task[str] | None = None
            status_line: StatusLine = "cant_get"
            turn_language = reply_language or config.conversation.default_language
            try:
                capture = asyncio.create_task(_capture(microphone, state, radio, control, cues))
                try:
                    audio, epoch = await asyncio.shield(capture)
                except asyncio.CancelledError:
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        if not capture.done() and not capture.cancelling():
                            capture.cancel()
                        await asyncio.gather(capture, return_exceptions=True)
                        raise
                    print(
                        "Capture interrupted by a radio call or telemetry change. Please ask again."
                    )
                    trace.finish("capture_interrupted")
                    pressed = True
                    status_line = (
                        "go_ahead_again"
                        if state.available and state.epoch == history_epoch
                        else "lost_telemetry"
                    )
                    continue
                if audio is None:
                    trace.finish("capture_ended")
                    return
                pressed = True
                started = time.perf_counter()
                trace.event(
                    "radio_capture_completed",
                    audio_duration_s=audio.duration_s,
                    sample_rate_hz=audio.sample_rate_hz,
                    history_entries=len(recent_dialogue),
                )
                if epoch != state.epoch or not state.available:
                    raise LiveTelemetryUnavailable()
                captured_frame = state.snapshot().context.frame
                trace.scope.update(
                    session_id=captured_frame.session_id,
                    source_sequence=captured_frame.sequence,
                )
                print("Transcribing...", flush=True)
                if control:
                    control.emit("phase", "transcribing")
                with radio_stage("stt"):
                    transcript = await recognizer.transcribe(audio)
                del audio
                trace.text(
                    "radio_transcription",
                    transcript.text,
                    status=transcript.status,
                    language=transcript.language,
                    reason=transcript.reason,
                    asr_elapsed_ms=transcript.elapsed_ms,
                )
                if transcript.language is not None and reply_language is None:
                    turn_language = transcript.language
                if transcript.status != "transcribed":
                    status_line = "say_again"
                    trace.finish("no_question", reason=transcript.reason or transcript.status)
                    print(f"No question submitted: {transcript.reason or transcript.status}.")
                    if control:
                        control.emit(
                            "notice", "No clear speech detected. Release PTT and try again."
                        )
                    continue
                if epoch != state.epoch or not state.available:
                    raise LiveTelemetryUnavailable()
                print(f"You ({transcript.language}): {transcript.text}", flush=True)
                if control:
                    control.emit("phase", "thinking")
                assert transcript.language is not None
                answer: ConversationReply | None = None
                prepared: PreparedEngineerResponse | None = None
                stand_by_s, limit_s = config.conversation.reply_budget.for_mode(compute())

                def say_stand_by(
                    language: RadioLanguage = turn_language,
                    trace: RadioTrace = trace,
                    after_s: float = stand_by_s,
                ) -> None:
                    nonlocal stand_by
                    trace.event("radio_stand_by", stand_by_s=after_s)
                    stand_by = asyncio.create_task(
                        say_status("stand_by", language, recorded_only=True)
                    )

                if intelligence is None:
                    assert session is not None
                    answer = await _within_budget(
                        session.ask(
                            transcript.text,
                            reply_language=reply_language or transcript.language,
                        ),
                        stand_by_s,
                        limit_s,
                        say_stand_by,
                    )
                else:
                    snapshot = state.snapshot()
                    frame = snapshot.context.frame
                    turn_sequence += 1
                    turn = DriverTurn(
                        turn_id=(
                            f"{frame.session_id}:{state.epoch}:{frame.sequence}:"
                            f"driver:{turn_sequence}"
                        ),
                        transcript=transcript.text,
                        received_at=datetime.now(UTC),
                        session_id=frame.session_id,
                        generation=state.epoch,
                        asr_language=transcript.language,
                        reply_language=reply_language or transcript.language,
                        recent_dialogue=tuple(recent_dialogue),
                    )
                    trace.scope.update(
                        turn_id=turn.turn_id,
                        session_id=frame.session_id,
                        generation=state.epoch,
                        source_sequence=frame.sequence,
                    )
                    trace.event("radio_question_started", history_entries=len(recent_dialogue))
                    try:
                        prepared = await _within_budget(
                            intelligence.prepare(turn), stand_by_s, limit_s, say_stand_by
                        )
                    except ReplyTimeLimit:
                        # Out of time while wording: say what the tools already read.
                        prepared = intelligence.reading_in_hand(turn)
                        if prepared is None:
                            raise
                        trace.event("radio_reading_in_hand")
                if epoch != state.epoch or not state.available:
                    raise LiveTelemetryUnavailable()
                print(f"ASR + reply processing: {time.perf_counter() - started:.2f}s")
                prepared_at = time.perf_counter()
                delivery = {"outcome": "not_started"}

                async def deliver(
                    queued_answer: ConversationReply | None = answer,
                    queued_response: PreparedEngineerResponse | None = prepared,
                    answer_epoch: int = epoch,
                    question: str = transcript.text,
                    trace: RadioTrace = trace,
                    delivery: dict[str, str] = delivery,
                    prepared_at: float = prepared_at,
                ) -> None:
                    grounded = None
                    if queued_response is not None:
                        if state.epoch != answer_epoch or not state.available:
                            raise LiveTelemetryUnavailable("live_session_changed")
                        assert intelligence is not None
                        grounded = await intelligence.ground(queued_response)
                        trace.text(
                            "radio_grounded_reply",
                            grounded.text,
                            action=grounded.action,
                            language=grounded.language,
                            evidence_ids=grounded.evidence_ids,
                            source_sequence=grounded.source_sequence,
                        )
                        if state.epoch != answer_epoch or not state.available:
                            raise LiveTelemetryUnavailable("live_session_changed")
                        if grounded.action == "silence":
                            delivery["outcome"] = "silence"
                            return
                        assert grounded.text is not None
                        refreshed = ConversationReply(
                            language=grounded.language,
                            text=grounded.text,
                            status=(
                                "clarification" if grounded.action == "clarify" else "answered"
                            ),
                            session_id=grounded.session_id,
                            source_sequence=grounded.source_sequence,
                            mode="live",
                        )
                    else:
                        assert queued_answer is not None
                        refreshed = state.refresh(queued_answer, answer_epoch)
                        trace.text(
                            "radio_grounded_reply",
                            refreshed.text,
                            action="speak",
                            language=refreshed.language,
                            source_sequence=refreshed.source_sequence,
                        )
                    print(f"Engineer ({refreshed.language}): {refreshed.text}", flush=True)
                    if speaker is not None:

                        def still_current() -> bool:
                            reason = (
                                "session_changed"
                                if state.epoch != answer_epoch
                                else "telemetry_unavailable"
                                if not state.available
                                else "delivery_timeout"
                                if time.perf_counter() - prepared_at
                                >= config.conversation.reply_delivery_timeout_s
                                else None
                            )
                            if reason is not None:
                                trace.event("radio_reply_discarded", reason=reason)
                            return reason is None

                        with radio_stage("tts"):
                            remaining = config.conversation.reply_delivery_timeout_s - (
                                time.perf_counter() - prepared_at
                            )
                            if remaining <= 0:
                                raise SpeechOutputError("tts_reply_expired")
                            result = await speaker.speak(
                                refreshed,
                                before_playback=still_current,
                                preparation_timeout_s=remaining,
                            )
                            trace.event(
                                "radio_tts_result",
                                played=result.played,
                                synthesis_ms=result.synthesis_ms,
                                playback_ms=result.playback_ms,
                                audio_duration_s=result.audio_duration_s,
                            )
                        delivery["outcome"] = "spoken" if result.played else "not_played"
                    else:
                        delivery["outcome"] = "text_only"
                    if (
                        delivery["outcome"] == "spoken" or (speaker is None and control is None)
                    ) and state.epoch == answer_epoch:
                        if queued_response is not None and grounded is not None:
                            assert intelligence is not None
                            commit = getattr(intelligence, "delivered", None)
                            if commit is not None:
                                commit(queued_response, grounded)
                        recent_dialogue.extend(
                            (f"driver: {question}", f"engineer: {refreshed.text}")
                        )
                        trace.event("radio_dialogue_committed", delivery=delivery["outcome"])

                queued_at = time.perf_counter()

                async def traced_deliver(
                    trace: RadioTrace = trace,
                    action: Callable[[], Awaitable[None]] = deliver,
                    queued_at: float = queued_at,
                    delivery: dict[str, str] = delivery,
                ) -> None:
                    with trace.bind():
                        trace.event(
                            "radio_delivery_started",
                            queue_wait_ms=round((time.perf_counter() - queued_at) * 1000, 3),
                        )
                        # The radio swallows a failed job, so note which status line fits.
                        try:
                            await action()
                        except LiveTelemetryUnavailable:
                            delivery["status_line"] = "lost_telemetry"
                            raise
                        except (
                            ContextEngineerError,
                            GroundingError,
                            IntelligenceBoundaryError,
                            LocalIntelligenceError,
                            TelemetryMemoryError,
                        ):
                            delivery["status_line"] = "cant_get"
                            raise

                trace.event("radio_answer_queued")
                with radio_stage("radio_delivery"):
                    outcome = await radio.answer(
                        traced_deliver, epoch, config.conversation.reply_delivery_timeout_s
                    )
                trace.finish(
                    delivery["outcome"] if outcome == "completed" else outcome,
                    radio_outcome=outcome,
                )
                heard = delivery["outcome"] == "spoken" or (
                    delivery["outcome"] == "text_only" and speaker is None and control is None
                )
                if outcome == "muted":
                    heard = True  # The driver muted the radio; play nothing.
                elif delivery.get("status_line") == "cant_get":
                    status_line = "cant_get"
                elif (
                    outcome == "invalidated"
                    or delivery.get("status_line") == "lost_telemetry"
                    or state.epoch != epoch
                    or not state.available
                ):
                    status_line = "lost_telemetry"
                elif outcome != "completed" or delivery["outcome"] == "not_played":
                    status_line = "missed"
                if outcome != "completed" or delivery["outcome"] == "not_played":
                    failure_outcome = outcome if outcome != "completed" else "not_played"
                    print(
                        f"Radio answer {failure_outcome}; no audio retry. "
                        "Release the key and ask again."
                    )
                    if control:
                        control.emit(
                            "notice",
                            f"Reply wasn't played ({failure_outcome}). Release PTT and ask again.",
                        )
                if session is not None and not (
                    delivery["outcome"] == "spoken"
                    or (delivery["outcome"] == "text_only" and control is None)
                ):
                    session.reset()
                print(
                    f"Ready for another question. Hold {binding_label(stt)} to talk.",
                    flush=True,
                )
            except ReplyTimeLimit:
                status_line = "no_answer"
                trace.finish("reply_time_limit")
                print("The engineer had no answer in time.")
                if control:
                    control.emit("notice", "The engineer had no answer in time.")
            except LiveTelemetryUnavailable as error:
                status_line = "lost_telemetry"
                trace.finish("telemetry_unavailable", reason=error_code(error))
                if session is not None:
                    session.reset()
                recent_dialogue.clear()
                print("Telemetry/session changed; that question was discarded. Please ask again.")
            except (
                ContextEngineerError,
                GroundingError,
                IntelligenceBoundaryError,
                LocalIntelligenceError,
                TelemetryMemoryError,
            ) as error:
                _LOGGER.warning(
                    "local intelligence failed; live telemetry continues",
                    extra={"event": "live_intelligence_failed", "reason": str(error)},
                )
                trace.finish("intelligence_failed", reason=error_code(error))
                print("The local engineer couldn't process that safely. Please ask again.")
                if control:
                    control.emit(
                        "notice", "The engineer couldn't process that safely. Please ask again."
                    )
            except SpeechInputError as error:
                # A busy radio means the driver is already hearing something.
                pressed = str(error) != "radio_busy_release_and_retry"
                status_line = (
                    "lost_telemetry" if str(error) == "live_telemetry_unavailable" else "say_again"
                )
                trace.finish("speech_input_failed", reason=error_code(error))
                print(f"Speech input: {error}. Release the key before trying again.")
                if control:
                    messages = {
                        "ptt_released_before_recording": (
                            "PTT was released before recording began. Hold it through the opening "
                            "sound, then speak and release."
                        ),
                        "microphone_no_audio_frames": (
                            "The microphone supplied no audio frames. Stop the engineer, select "
                            "your microphone explicitly, and use Test mic."
                        ),
                        "microphone_callback_failed": (
                            "Microphone capture failed. Check the local log and try Test mic."
                        ),
                    }
                    control.emit(
                        "notice",
                        messages.get(
                            str(error), f"Speech input: {error}. Release PTT and try again."
                        ),
                    )
            except BaseException as error:
                ending = True
                if stand_by is not None:
                    stand_by.cancel()
                trace.finish(
                    "cancelled"
                    if isinstance(error, asyncio.CancelledError)
                    else "unexpected_error",
                    reason=error_code(error),
                )
                raise
            finally:
                try:
                    if stand_by is not None and not ending:
                        await stand_by  # Short, and already queued ahead of the answer.
                    if pressed and not ending:
                        muted = control is not None and control.muted.is_set()
                        fallback = getattr(intelligence, "used_fact_fallback", False)
                        final = (
                            ("fallback" if fallback else "answered") if heard
                            else "muted" if muted
                            else await say_status(status_line, turn_language)
                        )
                        finals[final] += 1
                        trace.event(
                            "radio_turn_outcome",
                            final=final,
                            status_line=None if heard or muted else status_line,
                            turn_outcome=trace.outcome,
                            reason=trace.reason,
                        )
                finally:
                    trace.deactivate(trace_token)
    except BaseException as error:
        session_outcome = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
        session_reason = error_code(error)
        raise
    finally:
        if microphone is not None:
            await microphone.aclose()
        summary = session_summary(finals)
        _LOGGER.info(
            "live radio diagnostics ended",
            extra={
                "event": "radio_session_finished",
                "run_id": run_id,
                "outcome": session_outcome,
                "reason": session_reason,
                **summary,
            },
        )
        if summary["questions"]:
            print(
                f"Radio session: {summary['questions']} presses, "
                f"{finals['answered']} answered, {finals['fallback']} plain-fact fallback, "
                f"{finals['status']} status line, {finals['cue']} error cue, "
                f"{finals['none']} silent. Silence rate {summary['silence_rate']:.0%}, "
                f"fallback rate {summary['fallback_rate']:.0%}.",
                flush=True,
            )


# Spoken once per lost component, in the language the engineer answers in.
_GPU_LOST: dict[Literal["dialogue", "voice"], dict[RadioLanguage, str]] = {
    "dialogue": {
        "en": "GPU lost. Replies are moving to the CPU and will be slower.",
        "tr": "Ekran kartı devre dışı kaldı. Yanıtlar işlemciye geçiyor, yavaşlayacak.",
    },
    "voice": {
        "en": "GPU lost. My voice is on the CPU now and will be slower.",
        "tr": "Ekran kartı devre dışı kaldı. Sesim artık işlemcide, yavaşlayacak.",
    },
}


async def voice_iracing(
    config_path: Path,
    *,
    limit: int = 0,
    output: Path | None = None,
    input_device: int | None = None,
    ptt_key: str | None = None,
    output_device: int | None = None,
    text_only: bool = False,
    reply_language: RadioLanguage | None = None,
    app_config: AppConfig | None = None,
    control: LiveControl | None = None,
    persist_history: bool = False,
    history_database_path: Path | None = None,
    model_server: ConversationServer | None = None,
) -> int:
    # Existing recorder and policy pipeline are shared, not run in a second process.
    from race_engineer.cli import _read_iracing

    if limit < 0 or (output is not None and output.exists()):
        raise ValueError("invalid frame limit or recording directory already exists")
    config = app_config or load_config(config_path)
    if control is None:
        configure_logging(config.logging)
    input_settings = config.stt.model_dump()
    if input_device is not None:
        input_settings["input_device"] = input_device
    if ptt_key is not None:
        input_settings["ptt_key"] = ptt_key.upper()
        input_settings["ptt_binding"] = legacy_binding(ptt_key.upper()).model_dump()
    stt = SttConfig.model_validate(input_settings)
    output_settings = config.tts.model_dump()
    if output_device is not None:
        output_settings["output_device"] = output_device
    radio_tts = TtsConfig.model_validate(output_settings)
    cues = RadioCuePlayer(
        output_device=radio_tts.output_device,
        volume=radio_tts.volume,
        muted=(lambda: control.muted.is_set()) if control else (lambda: False),
        enabled=not text_only,
    )
    state = LiveRaceState(config.conversation.max_snapshot_age_s)
    telemetry_memory = BoundedTelemetryMemory()
    intelligence = live_intelligence(config.conversation, telemetry_memory)
    history = None
    if persist_history and config.history.enabled:
        history = DurableHistory.try_open(
            history_database_path or config.paths.database_path,
            retention_days=config.history.retention_days,
        )
    speaker = (
        ChatterboxSpeechBackend(
            radio_tts,
            notice=(lambda message: control.emit("notice", message)) if control else None,
            activity=(lambda value: control.emit("speech", value)) if control else None,
            fits_gpu=vram.speech_fits,
        )
        if radio_tts.enabled and not text_only
        else None
    )
    automatic = ChatterboxAnnouncementEngine(speaker) if speaker is not None else None
    radio = LiveRadio(
        automatic,
        capacity=config.tts.queue_capacity,
        activity=lambda value: control.emit("speech", value) if control else None,
        result_sink=(history.record_playback_result if history is not None else None),
        engine_unavailable_reason=(
            "audio_disabled" if text_only or not config.tts.enabled else "engine_unavailable"
        ),
    )
    radio.set_muted(control.muted.is_set() if control else False)
    bridge = LiveBridge(
        state,
        radio,
        control,
        result_sink=(history.record_playback_result if history is not None else None),
        telemetry_memory=telemetry_memory,
    )
    recognizer = QwenSpeechRecognizer(stt)
    tasks: list[asyncio.Task[object]] = []

    async def announce_gpu_lost(component: Literal["dialogue", "voice"]) -> None:
        if speaker is None:
            return
        language = reply_language or config.conversation.default_language
        notice = ConversationReply(
            language=language,
            text=_GPU_LOST[component][language],
            status="answered",
            session_id="gpu-lost",
            source_sequence=0,
            mode="live",
        )

        async def play() -> None:
            await speaker.speak(notice)

        await radio.answer(play, state.epoch, 30)

    async def warm_speech() -> None:
        assert speaker is not None
        # The backend reports a visible, latched failure. Never end telemetry
        # just because an optional speech runtime is missing/broken.
        with suppress(SpeechOutputError):
            await speaker.start()
            if await speaker.recover_on_cpu():
                await announce_gpu_lost("voice")
        await asyncio.Event().wait()

    async def watch_model_server() -> None:
        assert model_server is not None
        if await model_server.gpu_lost():
            # Speak while the CPU server loads, so the driver isn't left waiting.
            await asyncio.gather(model_server.restart_on_cpu(), announce_gpu_lost("dialogue"))
        await asyncio.Event().wait()

    async def watch_controls() -> None:
        assert control is not None
        muted = control.muted.is_set()
        while not control.stop.is_set():
            current = control.muted.is_set()
            if current != muted:
                muted = current
                radio.set_muted(muted)
            await asyncio.sleep(0.05)

    try:
        print("LIVE mode. Waiting for iRacing. Do not also run read-iracing or voice-replay.")
        if speaker is not None:
            # Own startup independently of interruptible radio jobs. A critical
            # arrival during loading must not cancel the one shared model load.
            tasks.append(asyncio.create_task(warm_speech()))
        telemetry = asyncio.create_task(
            _read_iracing(
                config_path,
                limit,
                output,
                live=bridge,
                app_config=config,
                history=history,
            )
        )
        dialogue = asyncio.create_task(
            live_dialogue(
                config,
                stt,
                state,
                radio,
                recognizer,
                speaker,
                reply_language,
                control,
                intelligence,
                cues,
                compute=lambda: (
                    model_server.effective.mode
                    if model_server is not None and model_server.effective is not None
                    else "cpu"
                ),
            )
        )
        watchdog = asyncio.create_task(bridge.watch_freshness())
        tasks.extend((telemetry, dialogue, watchdog))
        if control:
            tasks.append(asyncio.create_task(watch_controls()))
        if model_server is not None:
            tasks.append(asyncio.create_task(watch_model_server()))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        return 0
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await radio.aclose()
        finally:
            try:
                await recognizer.aclose()
            finally:
                if speaker is not None:
                    await speaker.aclose()
