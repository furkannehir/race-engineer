import asyncio
import logging
from datetime import UTC, datetime, timedelta

from test_speech_playback_queue import make_intent

from race_engineer.core.contracts import PlaybackResult, Utterance
from race_engineer.core.enums import InterruptionPolicy, PlaybackStatus
from race_engineer.radio_diagnostics import RadioTrace, radio_event
from race_engineer.tts.live_radio import LiveRadio


class Engine:
    async def speak(self, utterance: Utterance) -> PlaybackResult:
        radio_event("radio_tts_prepared")  # What the voice backend logs while speaking.
        return PlaybackResult(intent_id=utterance.intent_id, status=PlaybackStatus.COMPLETED)

    async def cancel(self) -> None:
        pass


def test_an_automatic_call_is_never_logged_as_part_of_a_drivers_question(caplog):
    async def run():
        radio = LiveRadio(Engine())
        question = RadioTrace("run", "question-1", scope={"generation": 1, "source_sequence": 7})
        with question.bind():
            # The driver's answer is the radio's first job, so its trace is current
            # when the radio's worker task starts.
            await radio.answer(lambda: asyncio.sleep(0), 0, 5)
        intent = make_intent(
            "flag", priority=40, deadline=datetime.now(UTC) + timedelta(seconds=5),
            interruption_policy=InterruptionPolicy.NEVER,
        )
        await radio.submit(intent, Utterance(intent_id="flag", text="Yellow flag."), 0)
        await asyncio.sleep(0.05)
        await radio.aclose()

    with caplog.at_level(logging.INFO):
        asyncio.run(asyncio.wait_for(run(), 2))
    leaked = [r for r in caplog.records if getattr(r, "event", "") == "radio_tts_prepared"]
    assert not any(getattr(r, "source_sequence", None) == 7 for r in leaked)
