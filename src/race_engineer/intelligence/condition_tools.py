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
                Reading(metric, round(seconds), f"Time left for {kind} repairs in the pits", "s")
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


_CAR_AREAS: dict[str, Callable[[TelemetryFrame], Readings]] = {
    "damage": _damage,
    "engine": _engine,
}


def _car(frame: TelemetryFrame, arguments: dict[str, Any]) -> Readings:
    if set(arguments) != {"about"} or arguments["about"] not in _CAR_AREAS:
        raise ValueError("get_car_condition needs one known area")
    return _CAR_AREAS[arguments["about"]](frame)


CONDITION_TOOLS: dict[str, Callable[[TelemetryFrame, dict[str, Any]], Readings]] = {
    "get_car_condition": _car,
}


def definitions() -> list[dict[str, Any]]:
    return [
        function_tool(
            "get_car_condition",
            "Read the state of the driver's OWN car. about=damage: whether repairs are needed "
            "and, once in the pits, their time. about=engine: warning lights. It does not say "
            "which part is damaged or how the car will handle.",
            {"about": {"type": "string", "enum": list(_CAR_AREAS)}},
            ["about"],
        ),
    ]


def read_condition(
    name: str, arguments: dict[str, Any], frame: TelemetryFrame, language: str
) -> tuple[list[EvidenceItem], list[str], dict[str, str]]:
    """Evidence, unavailable names and the meaning of each reading."""
    readings, missing = CONDITION_TOOLS[name](frame, arguments)
    evidence = [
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
    return (
        evidence,
        [metric + ":missing_current_value" for metric in missing],
        {PREFIX + item.metric: item.meaning for item in readings},
    )
