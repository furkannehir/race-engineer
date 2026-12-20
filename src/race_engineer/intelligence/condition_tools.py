"""Grouped readings of the car and session that need no calculation.

Each tool covers one topic a driver asks about and returns only facts the simulator
reports. A missing value is listed as unavailable, never turned into a healthy or empty
answer. Tool names group several readings because a small model picks worse from a long list.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from pydantic import JsonValue

from race_engineer.core.contracts import TelemetryFrame
from race_engineer.core.intelligence import EvidenceItem
from race_engineer.intelligence.native_model import function_tool

PREFIX = "ministral-read:condition:"


@dataclass(frozen=True)
class Reading:
    metric: str
    value: JsonValue
    meaning: str
    unit: str | None = None
    # The radio wording in English and Turkish, when value and unit aren't enough.
    say: tuple[str, str] | None = None


# Readings plus the names of the ones the simulator did not report.
Readings = tuple[list[Reading], list[str]]


def _phrase(metric: str, say: tuple[str, str], meaning: str) -> Reading:
    return Reading(metric, say[0], meaning, say=say)


_REPAIRS = {
    "required": ("repairs required", "zorunlu tamir var"),
    "optional": ("optional repairs only", "sadece isteğe bağlı tamir var"),
    "none": ("no repairs needed", "tamir gerekmiyor"),
}
_WARNINGS_TR = {
    "water temperature": "su sıcaklığı",
    "oil temperature": "yağ sıcaklığı",
    "fuel pressure": "yakıt basıncı",
    "oil pressure": "yağ basıncı",
}


def _duration(seconds: int) -> tuple[str, str]:
    minutes, rest = divmod(seconds, 60)
    english = [f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in (
        (minutes, "minute"), (rest, "second"),
    ) if n]
    turkish = [f"{n} {unit}" for n, unit in ((minutes, "dakika"), (rest, "saniye")) if n]
    return " ".join(english) or "0 seconds", " ".join(turkish) or "0 saniye"


def _damage(frame: TelemetryFrame) -> Readings:
    car = frame.car
    if car.repairs is None:
        return [], ["damage"]
    found = [_phrase("damage", _REPAIRS[car.repairs], "Whether the car is damaged")]
    for metric, seconds, kind in (
        ("required_repair_s", car.required_repair_s, "required"),
        ("optional_repair_s", car.optional_repair_s, "optional"),
    ):
        if seconds is not None:
            found.append(
                Reading(
                    metric,
                    round(seconds),
                    f"Time left for {kind} repairs in the pits",
                    "s",
                    _duration(round(seconds)),
                )
            )
    return found, []


def _engine(frame: TelemetryFrame) -> Readings:
    lit = frame.car.engine_warnings
    if lit is None:
        return [], ["engine_warnings"]
    say = (
        (
            " and ".join(lit) + " warning",
            " ve ".join(_WARNINGS_TR[name] for name in lit) + " uyarısı",
        )
        if lit
        else ("no warnings", "uyarı yok")
    )
    return [_phrase("engine_warnings", say, "Engine warning lights that are on now")], []


_COMPOUNDS_TR = {
    "soft": "yumuşak",
    "medium": "orta",
    "hard": "sert",
    "wet": "yağmur",
    "all purpose": "genel amaçlı",
}
TYRES = (
    ("front left", "sol ön"),
    ("front right", "sağ ön"),
    ("rear left", "sol arka"),
    ("rear right", "sağ arka"),
)


def _tyres(frame: TelemetryFrame) -> Readings:
    car = frame.car
    found: list[Reading] = []
    missing: list[str] = []
    if car.tyre_compound is None:
        missing.append("tyre_compound")
    else:
        name = car.tyre_compound
        found.append(
            _phrase(
                "tyre_compound", (name, _COMPOUNDS_TR.get(name, name)), "Tyre compound fitted now"
            )
        )
    if car.tread_at_last_pit_visit is None:
        if not found:
            return [], [*missing, "tyre_wear"]
        # Known state, not a gap in the data: the compound answer stands on its own.
        found.append(
            _phrase(
                "tyre_wear",
                ("not measured before a pit visit", "pit ziyaretinden önce ölçülmüyor"),
                "Tyre wear is unknown until the car has been to the pits",
            )
        )
    else:
        # The wording carries the age of the reading, so it can't be passed off as live.
        tread = [round(value) for value in car.tread_at_last_pit_visit]
        low = min(tread)
        worst = TYRES[tread.index(low)] if max(tread) > low else ("all four", "dördü de")
        found.append(
            _phrase(
                "most_worn_tyre",
                (
                    f"{worst[0]}, {low} percent left at your last pit visit",
                    f"{worst[1]}, son pit ziyaretinde yüzde {low} kalmıştı",
                ),
                "Most worn tyre and its remaining tread; no newer measurement exists",
            )
        )
    return found, missing


def _one_tyre(index: int) -> Callable[[TelemetryFrame], Readings]:
    def read(frame: TelemetryFrame) -> Readings:
        tread = frame.car.tread_at_last_pit_visit
        if tread is None:
            return _tyres(frame)
        left = round(tread[index])
        say = (
            f"{TYRES[index][0]}, {left} percent left at your last pit visit",
            f"{TYRES[index][1]}, son pit ziyaretinde yüzde {left} kalmıştı",
        )
        return [_phrase("tyre_tread", say, "That tyre's tread; no newer measurement exists")], []

    return read


_CAR_AREAS: dict[str, Callable[[TelemetryFrame], Readings]] = {
    "damage": _damage,
    "engine": _engine,
    "tyres": _tyres,
    **{f"{name[0]} tyre": _one_tyre(index) for index, name in enumerate(TYRES)},
}


_WETNESS_TR = {
    "dry": "kuru",
    "mostly dry": "büyük ölçüde kuru",
    "very lightly wet": "çok hafif ıslak",
    "lightly wet": "hafif ıslak",
    "moderately wet": "orta derecede ıslak",
    "very wet": "çok ıslak",
    "extremely wet": "aşırı ıslak",
}


def _surface(frame: TelemetryFrame) -> Readings:
    track = frame.track
    found: list[Reading] = []
    missing: list[str] = []
    if track.wetness is None:
        missing.append("track_wetness")
    else:
        found.append(
            _phrase(
                "track_wetness",
                (track.wetness, _WETNESS_TR[track.wetness]),
                "How wet the track is on average, not corner by corner",
            )
        )
    if track.wet_tyres_allowed is None:
        missing.append("wet_tyres")
    else:
        found.append(
            _phrase(
                "wet_tyres",
                ("wet tyres allowed", "yağmur lastiği serbest")
                if track.wet_tyres_allowed
                else ("wet tyres not allowed", "yağmur lastiği yasak"),
                "Whether race control allows wet tyres now; not advice to fit them",
            )
        )
    if track.raining is not None:
        found.append(
            _phrase(
                "rain",
                ("raining", "yağıyor") if track.raining else ("no rain", "yağmur yok"),
                "Rain at the start line now; not a forecast",
            )
        )
    return found, missing


def _temperature(frame: TelemetryFrame) -> Readings:
    found: list[Reading] = []
    missing: list[str] = []
    for metric, value, meaning in (
        ("track_temp", frame.track.track_temp_c, "Track surface temperature in Celsius"),
        ("air_temp", frame.track.air_temp_c, "Air temperature in Celsius"),
    ):
        if value is None:
            missing.append(metric)
        else:
            found.append(Reading(metric, round(value), meaning, "degrees"))
    return found, missing


_TRACK_AREAS: dict[str, Callable[[TelemetryFrame], Readings]] = {
    "surface": _surface,
    "temperature": _temperature,
}


def _points(metric: str, count: int, meaning: str) -> Reading:
    say = (f"{count} incident point{'' if count == 1 else 's'}", f"{count} olay puanı")
    return Reading(metric, count, meaning, "incidents", say)


def _incidents(frame: TelemetryFrame, arguments: dict[str, Any]) -> Readings:
    if arguments:
        raise ValueError("get_incidents takes no arguments")
    state = frame.incidents
    if state.driver is None:
        return [], ["incidents"]
    found = [_points("incidents", state.driver, "The driver's incident points this session")]
    counted = state.driver if state.team is None else state.team
    if counted != state.driver:
        found.append(_points("team_incidents", counted, "The whole team's points this session"))
    if state.limit == "unlimited":
        found.insert(
            0,
            _phrase(
                "incident_limit",
                ("no incident limit", "olay sınırı yok"),
                "This session has no incident limit",
            ),
        )
    elif state.limit is not None:
        found.append(
            _points(
                "incidents_left",
                max(0, state.limit - counted),
                "Points left before the limit, already calculated",
            )
        )
        found.append(_points("incident_limit", state.limit, "The session's incident limit"))
    return found, [] if state.limit is not None else ["incident_limit"]


# Every wording says "selected": a bare "45 litres" answers "add ten litres" like a promise.
NONE_SELECTED = ("none selected", "seçilmedi")


def _next_stop(frame: TelemetryFrame, arguments: dict[str, Any]) -> Readings:
    if arguments:
        raise ValueError("read_selected_stop_service takes no arguments")
    stop = frame.next_stop
    if stop is None:
        return [], ["next_stop_service"]
    fuel = round(stop.fuel_l, 1)
    found = [
        Reading(
            "fuel_to_add",
            fuel,
            "Fuel the driver has already selected; nothing was changed now",
            "l",
            (f"{fuel:g} litres selected", f"{fuel:g} litre seçili"),
        )
        if fuel
        else _phrase("fuel_to_add", NONE_SELECTED, "No fuel is selected")
    ]
    chosen = [name for name, change in zip(TYRES, stop.tyres, strict=True) if change]
    if not chosen:
        tyres = NONE_SELECTED
    elif len(chosen) == len(TYRES):
        tyres = ("all four selected", "dördü de seçili")
    else:
        tyres = (
            " and ".join(name for name, _ in chosen) + " selected",
            " ve ".join(name for _, name in chosen) + " seçili",
        )
    found.append(_phrase("tyre_change", tyres, "Tyres the driver has selected to change"))
    if stop.tyre_compound:
        name = stop.tyre_compound
        found.append(
            _phrase(
                "next_tyre_compound",
                (name, _COMPOUNDS_TR.get(name, name)),
                "Compound selected for those new tyres",
            )
        )
    extras = [
        say
        for ticked, say in (
            (stop.fast_repair, ("fast repair", "hızlı tamir")),
            (stop.tearoff, ("windshield tear-off", "cam filmi")),
        )
        if ticked
    ]
    if extras:
        found.append(
            _phrase(
                "other_service",
                (" and ".join(say[0] for say in extras), " ve ".join(say[1] for say in extras)),
                "Other services selected",
            )
        )
    return found, []


def _fastest_lap(frame: TelemetryFrame, arguments: dict[str, Any]) -> Readings:
    if arguments:
        raise ValueError("get_session_fastest_lap takes no arguments")
    fastest = frame.fastest_lap
    if fastest is None:
        return [], ["session_fastest_lap_s"]
    if fastest == "none":
        say = ("nobody has set a lap yet", "henüz kimse tur atmadı")
        return [_phrase("no_fastest_lap", say, "No car has a lap time this session")], []
    found = [
        Reading(
            "session_fastest_lap_s",
            fastest.time_s,
            "The fastest lap by ANY car this session; not necessarily the driver's own",
            "s",
        )
    ]
    if fastest.by_player:
        say = ("that's you", "o sensin")
    elif fastest.driver:
        say = (fastest.driver, fastest.driver)
    else:
        return found, ["fastest_driver"]
    found.append(_phrase("fastest_driver", say, "Who set that fastest lap"))
    return found, []


def _by_area(
    areas: dict[str, Callable[[TelemetryFrame], Readings]],
) -> Callable[[TelemetryFrame, dict[str, Any]], Readings]:
    def read(frame: TelemetryFrame, arguments: dict[str, Any]) -> Readings:
        if set(arguments) != {"about"} or arguments["about"] not in areas:
            raise ValueError("the reading needs one known area")
        return areas[arguments["about"]](frame)

    return read


CONDITION_TOOLS: dict[str, Callable[[TelemetryFrame, dict[str, Any]], Readings]] = {
    "get_car_condition": _by_area(_CAR_AREAS),
    "get_track_conditions": _by_area(_TRACK_AREAS),
    "get_incidents": _incidents,
    "read_selected_stop_service": _next_stop,
    "get_session_fastest_lap": _fastest_lap,
}


def definitions() -> list[dict[str, Any]]:
    return [
        function_tool(
            "get_car_condition",
            "Read the state of the driver's OWN car. about=damage: whether repairs are needed "
            "and, once in the pits, their time. about=engine: warning lights. about=tyres: "
            "compound fitted and the most worn tyre. For one tyre's wear name that tyre. Wear "
            "dates from the last pit visit. It does not say which part is damaged or how the "
            "car will handle.",
            {"about": {"type": "string", "enum": list(_CAR_AREAS)}},
            ["about"],
        ),
        function_tool(
            "get_track_conditions",
            "Read the track and weather NOW. about=surface: dry or wet, rain, and whether wet "
            "tyres are allowed. about=temperature: track and air. No forecast and no tyre advice.",
            {"about": {"type": "string", "enum": list(_TRACK_AREAS)}},
            ["about"],
        ),
        function_tool(
            "get_incidents",
            "ONLY for a QUESTION about the number of incident points (the 'x' count), the "
            "session limit or points left. A driver reporting contact or complaining about "
            "another car is reply_to_driver: this has no record of what happened.",
            {},
            [],
        ),
        function_tool(
            "read_selected_stop_service",
            "ONLY for a QUESTION about what the driver has already selected for the next pit "
            "stop: fuel to add, tyre change, compound, fast repair. An instruction to add, "
            "change, set or remove something is report_unavailable_information instead. "
            "No advice on what to select or when to stop.",
            {},
            [],
        ),
        function_tool(
            "get_session_fastest_lap",
            "Read the fastest lap of the SESSION by any car and who set it: best lap of the "
            "session, who is fastest or quickest. The driver's OWN best lap is "
            "get_best_lap_time.",
            {},
            [],
        ),
    ]


def _evidence(readings: list[Reading], frame: TelemetryFrame, language: str) -> list[EvidenceItem]:
    return [
        EvidenceItem(
            evidence_id=PREFIX + item.metric,
            session_id=frame.session_id,
            source_sequence=frame.sequence,
            observed_at=frame.observed_at,
            kind="measurement",
            temporal_scope="current",
            subject="player",
            metric=item.metric,
            value=item.value,
            unit=item.unit,
            claim=item.say[language == "tr"] if item.say else None,
            source_fields=("frame." + item.metric,),
            valid_until=frame.observed_at + timedelta(seconds=3),
        )
        for item in readings
    ]


TRACK_GAP_TOOLS = {"get_gap_ahead": "ahead", "get_gap_behind": "behind"}


def gaps_follow_the_track(frame: TelemetryFrame) -> bool:
    """Outside a race the order is set by lap times, so the next car in it can be anywhere."""
    return frame.session_type is not None and frame.session_type.casefold() != "race"


def read_track_gap(name: str, frame: TelemetryFrame, language: str) -> EvidenceItem | None:
    """The gap on the road: seconds, a clear road, or None when the simulator doesn't say."""
    side = TRACK_GAP_TOOLS[name]
    gap = frame.on_track.ahead_s if side == "ahead" else frame.on_track.behind_s
    if gap is None:
        return None
    if gap == "clear":
        say = ("no car within half a lap", "yarım tur içinde araç yok")
        return _evidence(
            [_phrase(f"clear_{side}", say, f"No car close {side} on track")], frame, language
        )[0]
    return EvidenceItem(
        evidence_id=f"track-gap:{side}",
        session_id=frame.session_id,
        source_sequence=frame.sequence,
        observed_at=frame.observed_at,
        kind="measurement",
        temporal_scope="current",
        subject=f"car_{side}",
        metric="gap_s",
        value=gap,
        unit="s",
        source_fields=(f"frame.on_track.{side}_s",),
        valid_until=frame.observed_at + timedelta(seconds=3),
    )


def read_condition(
    name: str, arguments: dict[str, Any], frame: TelemetryFrame, language: str
) -> tuple[list[EvidenceItem], list[str], dict[str, str]]:
    """Evidence, unavailable names and the meaning of each reading."""
    readings, missing = CONDITION_TOOLS[name](frame, arguments)
    return (
        _evidence(readings, frame, language),
        [metric + ":missing_current_value" for metric in missing],
        {PREFIX + item.metric: item.meaning for item in readings},
    )
