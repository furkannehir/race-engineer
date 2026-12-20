"""Damage, tyres, track, incidents and pit service: from the simulator's fields to speech."""

import asyncio
from pathlib import Path

import pytest
from test_lfm3_dialogue import call
from test_ministral_telemetry import ask, setup

from race_engineer.core.contracts import (
    CarCondition,
    FastestLap,
    Incidents,
    NextStopService,
    TrackConditions,
    TrackGaps,
    canonical_json,
)
from race_engineer.intelligence.fact_fallback import fallback_speech, radio_facts
from race_engineer.intelligence.local_model import LocalIntelligenceError
from race_engineer.intelligence.ministral_telemetry import bind_extended
from race_engineer.telemetry.iracing import normalize_sample
from race_engineer.telemetry.iracing.raw import IracingDriverMetadata, load_raw_samples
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
    # Recorded repairs run to several minutes.
    slow = CarCondition(repairs="required", required_repair_s=353.2, optional_repair_s=61)
    assert claims(DAMAGE, car=slow)[0]["required_repair_s"] == "5 minutes 53 seconds"
    assert claims(DAMAGE, "tr", car=slow)[0]["optional_repair_s"] == "1 dakika 1 saniye"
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


TYRES = call("get_car_condition", about="tyres")
WORN = CarCondition(tyre_compound="hard", tread_at_last_pit_visit=(94.2, 96.1, 97.4, 98.0))


def test_tyre_compound_uses_the_names_of_the_car():
    names = ("Hard", "Wet")
    assert normalized(tyre_compound=1, tyre_compound_names=names).car.tyre_compound == "wet"
    assert normalized(
        tyre_compound=0, tyre_compound_names=("AllPurpose",)
    ).car.tyre_compound == "all purpose"
    for index in (None, -1, 2):
        assert normalized(tyre_compound=index, tyre_compound_names=names).car.tyre_compound is None


def test_tread_is_the_most_worn_zone_and_full_tread_means_not_measured_yet():
    tread = (0.97, 0.95, 0.96, 0.98, 0.97, 0.99, 1.0, 0.9999, 1.0, 0.99, 0.98, 0.99)
    assert normalized(tyre_tread=tread).car.tread_at_last_pit_visit == pytest.approx(
        (95, 97, 99.99, 98)
    )
    # Recorded: every zone reads exactly 1.0 until the first visit to the pits.
    for unmeasured in ((1.0,) * 12, (), (0.9,) * 11, (-1.0,) * 12):
        assert normalized(tyre_tread=unmeasured).car.tread_at_last_pit_visit is None


def test_tyre_wear_always_says_it_dates_from_the_last_pit_visit():
    assert claims(TYRES, car=WORN)[0] == {
        "tyre_compound": "hard",
        "most_worn_tyre": "front left, 94 percent left at your last pit visit",
    }
    assert plain(TYRES, "tr", car=WORN) == (
        "Lastik, sert. En aşınmış, sol ön, son pit ziyaretinde yüzde 94 kalmıştı."
    )
    rear = call("get_car_condition", about="rear left tyre")
    assert plain(rear, car=WORN) == "Tread, rear left, 97 percent left at your last pit visit."
    assert plain(rear, "tr", car=WORN) == (
        "Diş, sol arka, son pit ziyaretinde yüzde 97 kalmıştı."
    )
    unmeasured = CarCondition(tyre_compound="wet")
    assert plain(rear, car=unmeasured) == plain(TYRES, car=unmeasured)
    even = WORN.model_copy(update={"tread_at_last_pit_visit": (99.9, 100.0, 100.0, 100.0)})
    assert claims(TYRES, car=even)[0]["most_worn_tyre"].startswith("all four, 100 percent")


def test_wear_before_a_pit_visit_is_called_unmeasured_not_fresh_or_missing():
    app, _ = app_with(
        ChatReply(None, (TYRES,)), ChatReply("You're on {{tyre_compound}} tyres."),
        car=CarCondition(tyre_compound="wet"),
    )
    answer = asyncio.run(app.respond(ask(app, "How are my tyres?")))
    assert answer.text == "You're on wet tyres."
    assert plain(TYRES, car=CarCondition(tyre_compound="wet")) == (
        "Tyres, wet. Wear, not measured before a pit visit."
    )
    assert claims(TYRES)[1] == (
        "tyre_compound:missing_current_value", "tyre_wear:missing_current_value",
    )


SURFACE = call("get_track_conditions", about="surface")
TEMPERATURE = call("get_track_conditions", about="temperature")


def test_track_fields_are_normalized_and_the_simulators_unknown_stays_unknown():
    wet = normalized(
        track_wetness=5, declared_wet=True, precipitation=0.02, track_temp_c=-1.5, air_temp_c=24.2,
    ).track
    assert wet == TrackConditions(
        wetness="moderately wet", wet_tyres_allowed=True, raining=True,
        track_temp_c=-1.5, air_temp_c=24.2,
    )
    assert normalized(track_wetness=1, precipitation=0.0).track.raining is False
    for level in (None, 0, 8, -1):
        assert normalized(track_wetness=level).track.wetness is None


def test_wet_tyre_question_is_answered_from_the_track_not_the_flags():
    # 2026-12-06 practice: "No active flags, so no wet tires."
    app, _ = app_with(
        ChatReply(None, (SURFACE,)),
        ChatReply("Track is {{track_wetness}}, {{wet_tyres}}."),
        track=TrackConditions(wetness="dry", wet_tyres_allowed=False, raining=False),
    )
    answer = asyncio.run(app.respond(ask(app, "Do I need wet tyres?")))
    assert answer.text == "Track is dry, wet tyres not allowed."


def test_surface_and_temperature_readings_stay_on_their_topic_in_both_languages():
    track = TrackConditions(
        wetness="lightly wet", wet_tyres_allowed=True, raining=True,
        track_temp_c=31.6, air_temp_c=24.2,
    )
    assert plain(SURFACE, track=track) == (
        "Track, lightly wet. Race control, wet tyres allowed."
    )
    assert plain(SURFACE, "tr", track=track) == (
        "Pist, hafif ıslak. Yarış yönetimi, yağmur lastiği serbest."
    )
    assert plain(TEMPERATURE, track=track) == (
        "Track temperature, 32 degrees. Air temperature, 24 degrees."
    )
    assert plain(TEMPERATURE, "tr", track=track) == (
        "Pist sıcaklığı, 32 derece. Hava sıcaklığı, 24 derece."
    )


@pytest.mark.parametrize("speech", ["Track's at 32 degrees.", "Track's at 32°C."])
def test_a_typed_temperature_is_checked_like_any_other_number(speech):
    track = TrackConditions(track_temp_c=31.6, air_temp_c=24.2)
    app, _ = app_with(ChatReply(None, (TEMPERATURE,)), ChatReply(speech), track=track)
    answer = asyncio.run(app.respond(ask(app, "Track temperature?")))
    assert answer.text == "Track's at 32 degrees."
    app, _ = app_with(
        ChatReply(None, (TEMPERATURE,)), ChatReply("It's 40 degrees."),
        ChatReply("It's 40 degrees."), track=track,
    )
    answer = asyncio.run(app.respond(ask(app, "Track temperature?")))
    assert answer.text == "Track temperature, 32 degrees. Air temperature, 24 degrees."


def test_unreported_weather_is_unavailable_and_never_dry():
    assert claims(SURFACE)[0] == {} and len(claims(SURFACE)[1]) == 2
    assert claims(TEMPERATURE)[0] == {} and len(claims(TEMPERATURE)[1]) == 2


INCIDENTS = call("get_incidents")


def test_incident_points_count_towards_the_limit():
    frame = normalized(driver_incidents=4, team_incidents=4, incident_limit=25)
    assert frame.incidents == Incidents(driver=4, team=4, limit=25)
    assert claims(INCIDENTS, incidents=frame.incidents)[0] == {
        "incidents": "4 incident points", "incidents_left": "21 incident points",
        "incident_limit": "25 incident points",
    }
    assert plain(INCIDENTS, "tr", incidents=frame.incidents) == (
        "Olaylar, 4 olay puanı. Sınıra kalan, 21 olay puanı."
    )


def test_a_team_limit_counts_the_teams_points():
    values, _ = claims(INCIDENTS, incidents=Incidents(driver=1, team=24, limit=25))
    assert values["incidents"] == values["incidents_left"] == "1 incident point"
    assert values["team_incidents"] == "24 incident points"
    over = claims(INCIDENTS, incidents=Incidents(driver=30, team=30, limit=25))[0]
    assert over["incidents_left"] == "0 incident points"


def test_no_limit_unknown_limit_and_unknown_count_are_three_different_answers():
    none = Incidents(driver=2, team=2, limit="unlimited")
    assert claims(INCIDENTS, incidents=none) == (
        {"incidents": "2 incident points", "incident_limit": "no incident limit"}, (),
    )
    # The limit comes first, so a plain answer about it doesn't stop at the count.
    assert plain(INCIDENTS, incidents=none) == (
        "This session, no incident limit. Incidents, 2 incident points."
    )
    assert claims(INCIDENTS, incidents=Incidents(driver=2))[1] == (
        "incident_limit:missing_current_value",
    )
    assert claims(INCIDENTS) == ({}, ("incidents:missing_current_value",))
    assert normalized(driver_incidents=-1).incidents.driver is None


NEXT_STOP = call("read_selected_stop_service")


def test_next_stop_selections_are_read_from_the_pit_service_boxes():
    names = ("Hard", "Wet")
    stop = normalized(
        pit_service_flags=0x7F, pit_service_fuel_l=45.04, pit_service_tyre_compound=1,
        tyre_compound_names=names,
    ).next_stop
    assert stop == NextStopService(
        fuel_l=45.04, tyres=(True,) * 4, tyre_compound="wet", fast_repair=True, tearoff=True,
    )
    # An amount stays typed in when its box is unticked; it won't be added.
    assert normalized(pit_service_flags=0x0, pit_service_fuel_l=45.0).next_stop == NextStopService()


def test_cleared_boxes_during_a_stop_are_unknown_not_nothing_selected():
    assert normalized(pit_service_flags=0, on_pit_road=True).next_stop is None
    assert normalized(pit_service_flags=1, on_pit_road=True).next_stop is not None
    assert normalized(pit_service_flags=None).next_stop is None
    assert claims(NEXT_STOP) == ({}, ("next_stop_service:missing_current_value",))


def test_next_stop_reading_in_both_languages():
    stop = NextStopService(
        fuel_l=45.04, tyres=(True, False, True, False), tyre_compound="wet", fast_repair=True,
    )
    assert claims(NEXT_STOP, next_stop=stop)[0] == {
        "fuel_to_add": "45 litres selected",
        "tyre_change": "front left and rear left selected",
        "next_tyre_compound": "wet", "other_service": "fast repair",
    }
    assert plain(NEXT_STOP, "tr", next_stop=stop) == (
        "Yakıt, 45 litre seçili. Yeni lastik, sol ön ve sol arka seçili."
    )
    assert plain(NEXT_STOP, next_stop=NextStopService(tyres=(True,) * 4)) == (
        "Fuel, none selected. New tyres, all four selected."
    )


@pytest.mark.parametrize("draft", [
    "45 litres selected.", "{{fuel_to_add}} already selected.", "45 litres.",
])
def test_next_stop_fuel_is_always_spoken_as_a_selection(draft):
    # "You're adding 30 litres" sounded like the engineer had carried out an instruction.
    app, _ = app_with(
        ChatReply(None, (NEXT_STOP,)), ChatReply(draft), next_stop=NextStopService(fuel_l=45),
    )
    answer = asyncio.run(app.respond(ask(app, "How much fuel at the stop?")))
    assert answer.text == "45 litres selected."


GAP_AHEAD, GAP_BEHIND = call("get_gap_ahead"), call("get_gap_behind")


def on_track(*cars, laps=None, pace_car=None, surface=None, in_pits=()):
    """Cars as (lap fraction, seconds from the line); the first one is the player."""
    count = len(cars)
    laps = laps or (100.0,) * count
    return normalized(
        session_type="Practice", player_car_idx=0,
        car_idx_lap_fraction=tuple(car[0] for car in cars),
        car_idx_est_time_s=tuple(car[1] for car in cars),
        car_idx_surface=surface or (3,) * count,
        car_idx_on_pit_road=tuple(index in in_pits for index in range(count)),
        drivers=tuple(
            IracingDriverMetadata(car_idx=i, class_lap_s=laps[i], is_pace_car=i == pace_car)
            for i in range(count)
        ),
    ).on_track


def test_the_gap_on_track_is_to_the_nearest_car_each_way():
    assert on_track((0.50, 48.0), (0.53, 51.24), (0.60, 58.0), (0.48, 45.5)) == TrackGaps(
        ahead_s=3.2, behind_s=2.5,
    )


def test_the_gap_on_track_crosses_the_start_line():
    assert on_track((0.99, 99.0), (0.01, 1.5)) == TrackGaps(ahead_s=2.5, behind_s="clear")
    assert on_track((0.01, 1.5), (0.99, 99.0)) == TrackGaps(ahead_s="clear", behind_s=2.5)


def test_another_class_is_timed_at_the_players_pace():
    # Half way round for both, but the faster car needs only 40 s to get there.
    assert on_track((0.50, 50.0), (0.55, 44.0), laps=(100.0, 80.0)).ahead_s == 5.0


def test_cars_off_the_circuit_do_not_count():
    cars = ((0.50, 50.0), (0.51, 51.0))
    clear = TrackGaps(ahead_s="clear", behind_s="clear")
    assert on_track(*cars, pace_car=1) == clear
    assert on_track(*cars, in_pits=(1,)) == clear
    assert on_track(*cars, surface=(3, -1)) == on_track(*cars, surface=(3, 1)) == clear
    assert on_track(*cars, surface=(3, 0)).ahead_s == 1.0  # Spinning off is still traffic.


def test_no_gap_on_track_from_the_pits_or_without_the_readings():
    cars = ((0.50, 50.0), (0.51, 51.0))
    assert on_track(*cars, in_pits=(0,)) == on_track(*cars, surface=(1, 3)) == TrackGaps()
    assert normalized(session_type="Practice").on_track == TrackGaps()


@pytest.mark.parametrize("session_type", ["Practice", "Lone Qualify", "Offline Testing"])
def test_gap_questions_outside_a_race_use_the_road_not_the_order(session_type):
    state = {"session_type": session_type, "on_track": TrackGaps(ahead_s=3.2, behind_s=1.0)}
    app, model = app_with(
        ChatReply(None, (GAP_AHEAD,)), ChatReply("Car ahead is 3.2 seconds up the road."), **state,
    )
    answer = asyncio.run(app.respond(ask(app, "Gap ahead")))
    assert answer.text == "Car ahead is 3.2 seconds up the road."
    assert "nearest car on track ahead of the driver" in model.requests[1][0][-1]["content"]
    app, _ = app_with(
        ChatReply(None, (GAP_BEHIND,)), ChatReply("You're 1 second behind."),
        ChatReply("You're 1 second behind."), **state,
    )
    answer = asyncio.run(app.respond(ask(app, "Gap behind")))
    assert answer.text == "Gap behind, 1 second."  # The reversed claim never reaches the radio.


def test_a_race_keeps_the_gap_to_the_car_on_the_same_lap():
    gaps = TrackGaps(ahead_s=9.9, behind_s=9.9)
    raced, _ = app_with(session_type="Race", on_track=gaps)
    untouched, _ = app_with()
    for operation in (GAP_AHEAD, GAP_BEHIND):
        (gap,), (expected,) = raced._tools((operation,))[1], untouched._tools((operation,))[1]
        assert gap.value == expected.value != 9.9


def test_a_clear_road_is_an_answer_and_an_unknown_gap_is_not():
    clear = {"session_type": "Practice", "on_track": TrackGaps(ahead_s="clear", behind_s="clear")}
    for language, operation, expected in (
        ("en", GAP_AHEAD, "Ahead, no car within half a lap."),
        ("tr", GAP_BEHIND, "Arkanda, yarım tur içinde araç yok."),
    ):
        assert plain(operation, language, **clear) == expected
    app, _ = app_with(
        ChatReply(None, (GAP_AHEAD,)), ChatReply("{{clear_ahead}}."),
        ChatReply(None, (call("recall_radio_reading", quantity="gap_ahead"),)),
        ChatReply("I said {{clear_ahead}}."), **clear,
    )
    assert asyncio.run(app.respond(ask(app, "Gap ahead"))).text == "no car within half a lap."
    recalled = asyncio.run(app.respond(ask(app, "What did you say?")))
    assert recalled.text == "I said no car within half a lap."
    app, _ = app_with(session_type="Practice")
    _, evidence, unknowns = app._tools((GAP_AHEAD,))
    assert not evidence and unknowns == ("gap_ahead:missing_current_value",)


FASTEST = call("get_session_fastest_lap")
RIVAL = FastestLap(time_s=92.4312, by_player=False, driver="Max Ten Brink")


def fastest(*laps, **changes):
    names = ("Me Myself", "Max Ten Brink", None, "Pace Car")
    return normalized(
        player_car_idx=0, car_idx_best_lap_s=laps,
        drivers=tuple(
            IracingDriverMetadata(car_idx=i, name=name, is_pace_car=name == "Pace Car")
            for i, name in enumerate(names)
        ), **changes,
    )


def test_the_fastest_lap_is_the_best_by_any_driver():
    assert fastest(93.0, 92.4312, 94.0, 80.0).fastest_lap == RIVAL
    assert fastest(91.0, 92.4312).fastest_lap.by_player
    assert fastest(-1.0, 0.0, -1.0).fastest_lap == "none"
    assert fastest().fastest_lap is None


def test_the_fastest_drivers_name_is_never_written_to_a_recording():
    frame = fastest(93.0, 92.4312)
    assert frame.fastest_lap.driver == "Max Ten Brink"
    assert "Brink" not in canonical_json(frame) + repr(frame)


def test_fastest_lap_answer_gives_the_lap_and_the_driver():
    app, model = app_with(
        ChatReply(None, (FASTEST,)), fastest_lap=RIVAL,
    )
    answer = asyncio.run(app.respond(ask(app, "Who is the fastest?")))
    assert answer.text == "Fastest lap, one thirty two point four. Fastest driver, Max Ten Brink."
    assert len(model.requests) == 1
    mine = FastestLap(time_s=92.4, by_player=True, driver="Me Myself")
    assert claims(FASTEST, fastest_lap=mine)[0]["fastest_driver"] == "that's you"
    assert plain(FASTEST, "tr", fastest_lap=mine).endswith("En hızlı sürücü, o sensin.")


def test_a_repeated_fastest_lap_keeps_its_driver():
    app, model = app_with(
        ChatReply(None, (FASTEST,)), ChatReply(None, (call("recall_radio_reading"),)),
        ChatReply(None, (GAP_AHEAD,)), ChatReply("{{gap}} seconds."), fastest_lap=RIVAL,
    )
    asyncio.run(app.respond(ask(app, "Who is the fastest?")))
    assert asyncio.run(app.respond(ask(app, "Say again?"))).text == (
        "Last call was: Fastest lap, one thirty two point four. Fastest driver, Max Ten Brink."
    )
    assert len(model.requests) == 2
    # The next question gets its own answer, not the fastest lap again.
    assert "seconds" in asyncio.run(app.respond(ask(app, "Gap ahead"))).text


def test_a_typed_driver_name_cannot_stand_in_for_the_reading():
    app, _ = app_with(fastest_lap=RIVAL)
    _, evidence, _ = app._tools((FASTEST,))
    with pytest.raises(LocalIntelligenceError, match="dialogue_state_reference_required"):
        bind_extended("Lewis Hamilton, {{session_fastest_lap_s}}.", evidence)


def test_no_lap_yet_and_an_unknown_fastest_lap_are_different_answers():
    assert plain(FASTEST, fastest_lap="none") == "Fastest lap, nobody has set a lap yet."
    assert claims(FASTEST) == ({}, ("session_fastest_lap_s:missing_current_value",))
    nameless = RIVAL.model_copy(update={"driver": None})
    values, unknowns = claims(FASTEST, fastest_lap=nameless)
    assert set(values) == {"session_fastest_lap_s"}
    assert unknowns == ("fastest_driver:missing_current_value",)
