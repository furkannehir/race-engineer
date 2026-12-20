"""Damage, tyres, track, incidents and pit service: from the simulator's fields to speech."""

import asyncio
from pathlib import Path

import pytest
from test_lfm3_dialogue import call
from test_ministral_telemetry import ask, setup

from race_engineer.core.contracts import CarCondition
from race_engineer.intelligence.fact_fallback import fallback_speech, radio_facts
from race_engineer.intelligence.local_model import LocalIntelligenceError
from race_engineer.telemetry.iracing import normalize_sample
from race_engineer.telemetry.iracing.raw import load_raw_samples
from scripts.lfm3_dialogue import ChatReply

ROOT = Path(__file__).parents[1]
DAMAGE = call("get_car_condition", about="damage")
ENGINE = call("get_car_condition", about="engine")


def normalized(**changes):
    sample = load_raw_samples(ROOT / "fixtures/iracing/m1_sample/raw_samples.jsonl")[0]
    frame = normalize_sample(sample.model_copy(update=changes))
    assert frame is not None
    return frame


def app_with(*replies, **frame_changes):
    app, memory, model = setup(*replies)
    latest = memory.latest_context()
    frame = latest.frame.model_copy(update={
        "sequence": latest.frame.sequence + 1,
        "session_time_s": latest.frame.session_time_s + 1,
        **frame_changes,
    })
    memory.update(latest.model_copy(update={"frame": frame}))
    return app, model


def claims(operation, language="en", **frame_changes):
    app, _ = app_with(**frame_changes)
    app.read_tools.language = language
    _, evidence, unknowns = app._tools((operation,))
    return {item.metric: item.claim for item in evidence}, unknowns


def plain(operation, language="en", **frame_changes):
    """What the driver hears when the model's own wording is rejected twice."""
    app, _ = app_with(**frame_changes)
    app.read_tools.language = language
    _, evidence, _ = app._tools((operation,))
    tokens = {item.evidence_id: item.claim for item in evidence}
    return fallback_speech(radio_facts(evidence, tokens, language))


@pytest.mark.parametrize("lights,flags,expected", [
    (0x0000, 0, "none"),
    (0x0100, 0, "optional"),
    (0x0180, 0, "required"),
    (0x0010, 0, "none"),  # The pit limiter is not a fault.
    (0x0000, 0x100000, "required"),  # Recorded: repair flag shown, no warning light.
    (None, 0, None),
])
def test_damage_comes_from_the_warning_lights_and_the_repair_flag(lights, flags, expected):
    # On track the repair timers read zero even in a wrecked car.
    frame = normalized(
        engine_warnings=lights, session_flags=flags, required_repair_s=0.0, optional_repair_s=0.0,
    )
    assert frame.car.repairs == expected
    assert frame.car.required_repair_s is None and frame.car.optional_repair_s is None


def test_engine_warnings_ignore_pressure_lights_of_a_stopped_engine():
    assert normalized(engine_warnings=0x0001 | 0x0004).car.engine_warnings == (
        "water temperature", "oil pressure",
    )
    assert normalized(engine_warnings=0x0008 | 0x0002 | 0x0004).car.engine_warnings == ()
    assert normalized(engine_warnings=None).car.engine_warnings is None


def test_damage_and_engine_readings_stay_on_their_topic_in_both_languages():
    car = CarCondition(
        repairs="required", required_repair_s=20.04, optional_repair_s=41.3,
        engine_warnings=("water temperature", "oil pressure"),
    )
    values, unknowns = claims(DAMAGE, car=car)
    assert not unknowns and values == {
        "damage": "repairs required", "required_repair_s": "20 seconds",
        "optional_repair_s": "41 seconds",
    }
    assert claims(DAMAGE, "tr", car=car)[0] == {
        "damage": "zorunlu tamir var", "required_repair_s": "20 saniye",
        "optional_repair_s": "41 saniye",
    }
    assert plain(ENGINE, car=car) == "Engine, water temperature and oil pressure warning."
    assert plain(ENGINE, "tr", car=car) == "Motor, su sıcaklığı ve yağ basıncı uyarısı."
    assert plain(ENGINE, car=CarCondition(engine_warnings=())) == "Engine, no warnings."
    assert plain(DAMAGE, car=car) == "Damage, repairs required. Required repairs, 20 seconds."
    assert plain(DAMAGE, "tr", car=CarCondition(repairs="none")) == "Hasar, tamir gerekmiyor."


def test_unreported_damage_is_unavailable_and_never_a_healthy_car():
    app, model = app_with(ChatReply(None, (DAMAGE,)))
    answer = asyncio.run(app.respond(ask(app, "Any damage?")))
    assert not answer.evidence_ids and answer.text == "I don't have that data available here."
    assert len(model.requests) == 1


def test_damage_question_is_answered_from_the_reading():
    app, _ = app_with(
        ChatReply(None, (DAMAGE,)), ChatReply("We've got damage, {{damage}}."),
        car=CarCondition(repairs="required", engine_warnings=()),
    )
    answer = asyncio.run(app.respond(ask(app, "Any damage?")))
    assert answer.text == "We've got damage, repairs required."


@pytest.mark.parametrize("arguments", [{}, {"about": "brakes"}, {"about": "damage", "x": 1}])
def test_car_condition_rejects_unknown_areas(arguments):
    app, _ = app_with()
    with pytest.raises(LocalIntelligenceError, match="dialogue_invalid_tool_arguments"):
        app._tools((call("get_car_condition", **arguments),))
