"""Pure conversion from selected iRacing fields to stable domain contracts."""

import math
import re
from typing import Literal

from race_engineer.core.contracts import (
    CarCondition,
    FastestLap,
    Incidents,
    NextStopService,
    OpponentState,
    PlayerState,
    TelemetryFrame,
    TrackConditions,
    TrackGaps,
)
from race_engineer.core.enums import RaceFlag, SessionPhase
from race_engineer.telemetry.iracing.raw import IracingDriverMetadata, IracingRawSample

FLAG_CHECKERED = 0x0001
FLAG_WHITE = 0x0002
FLAG_GREEN = 0x0004
FLAG_YELLOW = 0x0008
FLAG_RED = 0x0010
FLAG_BLUE = 0x0020
FLAG_YELLOW_WAVING = 0x0100
FLAG_CAUTION = 0x4000
FLAG_CAUTION_WAVING = 0x8000
FLAG_BLACK = 0x010000
FLAG_REPAIR = 0x100000

# EngineWarnings bits. The pit limiter and rev limiter are not faults.
WARNING_STALLED = 0x0008
WARNING_REQUIRED_REPAIR = 0x0080
WARNING_OPTIONAL_REPAIR = 0x0100
ENGINE_FAULTS = (
    (0x0001, "water temperature"),
    (0x0040, "oil temperature"),
    (0x0002, "fuel pressure"),
    (0x0004, "oil pressure"),
)
# A stopped engine has no fuel or oil pressure, so those lights mean nothing then.
PRESSURE_WARNINGS = 0x0002 | 0x0004

SESSION_PARADE_LAPS = 3
SESSION_RACING = 4
SESSION_CHECKERED = 5
SESSION_COOL_DOWN = 6

# CarIdxTrackSurface values for a car that is out on the circuit: off track, approaching
# the pits and on track. The others are "not in the world" and "in a pit stall".
ON_CIRCUIT = frozenset({0, 2, 3})

# PitSvFlags bits: one per tyre from the front left, then the other services.
SERVICE_FUEL = 0x10
SERVICE_TEAROFF = 0x20
SERVICE_FAST_REPAIR = 0x40

# TrackWetness, starting at 1. Zero is the simulator's own "unknown".
WETNESS = (
    "dry",
    "mostly dry",
    "very lightly wet",
    "lightly wet",
    "moderately wet",
    "very wet",
    "extremely wet",
)

CAPABILITY_VARIABLES: dict[str, frozenset[str]] = {
    "flags": frozenset({"SessionFlags"}),
    "fuel": frozenset({"FuelLevel"}),
    "gaps": frozenset({"CarIdxF2Time", "CarIdxLapCompleted", "CarIdxPosition", "PlayerCarIdx"}),
    "lap": frozenset({"Lap"}),
    "lap_timing": frozenset({"LapLastLapTime", "LapBestLapTime"}),
    "race_progress": frozenset({"LapCompleted", "SessionLapsTotal", "SessionLapsRemainEx"}),
    "opponents": frozenset({"CarIdxPosition", "PlayerCarIdx"}),
    "pit": frozenset({"OnPitRoad"}),
    "position": frozenset({"PlayerCarPosition"}),
    "replay": frozenset({"IsReplayPlaying"}),
    "session": frozenset({"SessionNum", "SessionState", "SessionUniqueID"}),
    "speed": frozenset({"Speed"}),
    "traffic_distance": frozenset({"CarDistAhead", "CarDistBehind"}),
}


def _valid_non_negative(value: float | None) -> float | None:
    if value is None or not math.isfinite(value) or value < 0:
        return None
    return value


def _valid_positive_int(value: int | None) -> int | None:
    return value if value is not None and value > 0 else None


def _positive(value: float | None) -> float | None:
    value = _valid_non_negative(value)
    return value if value is not None and value > 0 else None


def _lap_limit(value: int | None, *, zero: bool = False) -> int | None:
    # SDK's unlimited lap-count sentinel must never become a race distance.
    return value if value is not None and (0 if zero else 1) <= value < 32767 else None


def _session_duration(value: float | None, *, zero: bool = False) -> float | None:
    value = _valid_non_negative(value)
    # Unlimited sessions use the SDK's seven-day duration sentinel.
    return value if value is not None and (zero or value > 0) and value < 604800 else None


def _valid_count(value: int | None) -> int | None:
    return value if value is not None and value >= 0 else None


def _at[T](values: tuple[T, ...], index: int) -> T | None:
    return values[index] if 0 <= index < len(values) else None


def _driver_id(driver: IracingDriverMetadata | None, car_idx: int) -> str:
    if driver is not None and driver.user_id is not None and driver.user_id > 0:
        return f"iracing:user:{driver.user_id}"
    return f"iracing:car:{car_idx}"


def _blue_flag_is_applicable(sample: IracingRawSample) -> bool:
    """Reject transient/global blue bits that cannot apply to the player's race car."""

    if sample.player_car_idx is None or _valid_positive_int(sample.player_position) is None:
        return False
    session_type = (sample.session_type or "").casefold()
    if not session_type:
        return False
    if session_type != "race":
        return True

    player_idx = sample.player_car_idx
    player_lap = _at(sample.car_idx_laps_completed, player_idx)
    if player_lap is None or player_lap < 0:
        return False
    pace_car_indices = {driver.car_idx for driver in sample.drivers if driver.is_pace_car}
    return any(
        car_idx != player_idx
        and opponent_lap > player_lap
        and (_at(sample.car_idx_positions, car_idx) or 0) > 0
        and car_idx not in pace_car_indices
        for car_idx, opponent_lap in enumerate(sample.car_idx_laps_completed)
    )


def _flags(sample: IracingRawSample) -> tuple[RaceFlag, ...]:
    bitfield = sample.session_flags
    if bitfield is None:
        return ()
    mapping = (
        (FLAG_CHECKERED, RaceFlag.CHECKERED),
        (FLAG_WHITE, RaceFlag.WHITE),
        (FLAG_GREEN, RaceFlag.GREEN),
        (FLAG_YELLOW | FLAG_YELLOW_WAVING | FLAG_CAUTION | FLAG_CAUTION_WAVING, RaceFlag.YELLOW),
        (FLAG_RED, RaceFlag.RED),
    )
    flags = [flag for mask, flag in mapping if bitfield & mask]
    if bitfield & FLAG_BLUE and _blue_flag_is_applicable(sample):
        flags.append(RaceFlag.BLUE)
    if bitfield & FLAG_BLACK:
        flags.append(RaceFlag.BLACK)
    return tuple(flags)


def _session_phase(state: int | None, flags: tuple[RaceFlag, ...]) -> SessionPhase:
    if RaceFlag.CHECKERED in flags or state in {SESSION_CHECKERED, SESSION_COOL_DOWN}:
        return SessionPhase.CHECKERED
    if state == SESSION_PARADE_LAPS:
        return SessionPhase.FORMATION
    if state == SESSION_RACING:
        return SessionPhase.CAUTION if RaceFlag.YELLOW in flags else SessionPhase.GREEN
    return SessionPhase.UNKNOWN


def _same_lap_gap(
    sample: IracingRawSample,
    player_idx: int,
    opponent_idx: int,
) -> float | None:
    if (sample.session_type or "").casefold() != "race":
        return None
    player_lap = _at(sample.car_idx_laps_completed, player_idx)
    opponent_lap = _at(sample.car_idx_laps_completed, opponent_idx)
    player_f2 = _at(sample.car_idx_f2_time_s, player_idx)
    opponent_f2 = _at(sample.car_idx_f2_time_s, opponent_idx)
    if (
        player_lap is None
        or opponent_lap != player_lap
        or player_f2 is None
        or opponent_f2 is None
        or player_f2 < 0
        or opponent_f2 < 0
        or not math.isfinite(player_f2)
        or not math.isfinite(opponent_f2)
    ):
        return None
    return opponent_f2 - player_f2


def _track_gaps(sample: IracingRawSample, player_idx: int) -> TrackGaps:
    """Time to the nearest car on the road each way, from iRacing's own lap-time estimate.

    Each car counts as ahead or behind by the shorter way round, up to half a lap. The
    estimate runs from zero at the line, so a pair either side of it needs a lap added.
    """
    cars = {driver.car_idx: driver for driver in sample.drivers}

    def place(car_idx: int) -> tuple[float, float] | None:
        fraction = _at(sample.car_idx_lap_fraction, car_idx)
        estimate = _valid_non_negative(_at(sample.car_idx_est_time_s, car_idx))
        if (
            _at(sample.car_idx_surface, car_idx) not in ON_CIRCUIT
            or _at(sample.car_idx_on_pit_road, car_idx) is not False
            or fraction is None
            or not 0 <= fraction <= 1
            or estimate is None
        ):
            return None
        return fraction, estimate

    player = place(player_idx)
    lap = cars[player_idx].class_lap_s if player_idx in cars else None
    if player is None or lap is None:
        return TrackGaps()
    nearest: dict[bool, tuple[float, float]] = {}
    for car_idx, car in cars.items():
        other = place(car_idx)
        if car_idx == player_idx or car.is_pace_car or other is None:
            continue
        # Another class covers the same stretch in a different time; use the player's pace.
        pace = lap / car.class_lap_s if car.class_lap_s else 1
        distance, seconds = other[0] - player[0], other[1] * pace - player[1]
        if abs(distance) > 0.5:
            way = -1 if distance > 0 else 1
            distance, seconds = distance + way, seconds + way * lap
        ahead = distance > 0
        if ahead not in nearest or abs(distance) < nearest[ahead][0]:
            nearest[ahead] = abs(distance), max(0.0, seconds if ahead else -seconds)
    return TrackGaps(
        ahead_s=round(nearest[True][1], 1) if True in nearest else "clear",
        behind_s=round(nearest[False][1], 1) if False in nearest else "clear",
    )


def _fastest_lap(
    sample: IracingRawSample, player_idx: int
) -> FastestLap | Literal["none"] | None:
    cars = {driver.car_idx: driver for driver in sample.drivers}
    if not sample.car_idx_best_lap_s or player_idx not in cars:
        return None
    laps = [
        (time_s, car_idx)
        for car_idx, time_s in enumerate(sample.car_idx_best_lap_s)
        if math.isfinite(time_s)
        and time_s > 0
        and car_idx in cars
        and not cars[car_idx].is_pace_car
    ]
    if not laps:
        return "none"
    time_s, car_idx = min(laps)
    return FastestLap(
        time_s=time_s, by_player=car_idx == player_idx, driver=cars[car_idx].name
    )


def _opponents(sample: IracingRawSample, player_idx: int) -> tuple[OpponentState, ...]:
    drivers = {driver.car_idx: driver for driver in sample.drivers}
    opponents: list[OpponentState] = []
    for car_idx, position in enumerate(sample.car_idx_positions):
        driver = drivers.get(car_idx)
        if car_idx == player_idx or position <= 0 or (driver is not None and driver.is_pace_car):
            continue
        opponents.append(
            OpponentState(
                driver_id=_driver_id(driver, car_idx),
                position=position,
                lap_number=_valid_count(_at(sample.car_idx_laps_completed, car_idx)),
                gap_to_player_s=_same_lap_gap(sample, player_idx, car_idx),
            )
        )
    return tuple(
        sorted(opponents, key=lambda opponent: (opponent.position or 10_000, opponent.driver_id))
    )


def _tyre_compound(index: int | None, names: tuple[str, ...]) -> str | None:
    name = _at(names, index) if index is not None else None
    # The session lists names such as "Hard" and "AllPurpose".
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower() if name else None


def _tread_at_last_pit_visit(
    tread: tuple[float, ...],
) -> tuple[float, float, float, float] | None:
    """The most worn zone of each tyre, in percent.

    Exactly full tread everywhere is the value before the first measurement, not a reading.
    """
    if (
        len(tread) != 12
        or any(not 0 <= value <= 1 for value in tread)
        or all(value == 1 for value in tread)
    ):
        return None
    fl, fr, rl, rr = (100 * min(tread[start : start + 3]) for start in range(0, 12, 3))
    return fl, fr, rl, rr


def _car_condition(sample: IracingRawSample) -> CarCondition:
    """Damage comes from the warning lights and repair flag, not from the repair timers.

    In recorded sessions the timers read zero on track in damaged cars and fill in only at
    the pit stall, so zero must never be read as a healthy car.
    """
    lights = sample.engine_warnings
    repair_flag = bool((sample.session_flags or 0) & FLAG_REPAIR)
    repairs: Literal["none", "optional", "required"] | None
    if repair_flag or (lights is not None and lights & WARNING_REQUIRED_REPAIR):
        repairs = "required"
    elif lights is None:
        repairs = None
    else:
        repairs = "optional" if lights & WARNING_OPTIONAL_REPAIR else "none"
    warnings: tuple[str, ...] | None = None
    if lights is not None:
        if lights & WARNING_STALLED:
            lights &= ~PRESSURE_WARNINGS
        warnings = tuple(name for bit, name in ENGINE_FAULTS if lights & bit)
    return CarCondition(
        repairs=repairs,
        required_repair_s=_positive(sample.required_repair_s),
        optional_repair_s=_positive(sample.optional_repair_s),
        engine_warnings=warnings,
        tyre_compound=_tyre_compound(sample.tyre_compound, sample.tyre_compound_names),
        tread_at_last_pit_visit=_tread_at_last_pit_visit(sample.tyre_tread),
    )


def _track_conditions(sample: IracingRawSample) -> TrackConditions:
    level = sample.track_wetness
    return TrackConditions.model_validate(
        {
            "wetness": _at(WETNESS, level - 1) if level is not None else None,
            "wet_tyres_allowed": sample.declared_wet,
            "raining": sample.precipitation > 0 if sample.precipitation is not None else None,
            "track_temp_c": sample.track_temp_c,
            "air_temp_c": sample.air_temp_c,
        }
    )


def _next_stop(sample: IracingRawSample) -> NextStopService | None:
    flags = sample.pit_service_flags
    # The simulator clears the selections during a stop, so none there proves nothing.
    if flags is None or (sample.on_pit_road and not flags):
        return None
    fuel = _valid_non_negative(sample.pit_service_fuel_l)
    if flags & SERVICE_FUEL and fuel is None:
        return None
    tyres = (bool(flags & 1), bool(flags & 2), bool(flags & 4), bool(flags & 8))
    names = sample.tyre_compound_names
    return NextStopService(
        fuel_l=fuel if flags & SERVICE_FUEL and fuel is not None else 0,
        tyres=tyres,
        # Naming the compound only matters when the car has a choice.
        tyre_compound=_tyre_compound(sample.pit_service_tyre_compound, names)
        if any(tyres) and len(names) > 1
        else None,
        fast_repair=bool(flags & SERVICE_FAST_REPAIR),
        tearoff=bool(flags & SERVICE_TEAROFF),
    )


def normalize_sample(sample: IracingRawSample) -> TelemetryFrame | None:
    """Return `None` until the source exposes the minimum identity and timing fields."""

    if (
        sample.session_unique_id is None
        or sample.session_num is None
        or sample.session_num < 0
        or sample.session_tick is None
        or sample.session_time_s is None
        or sample.session_time_s < 0
        or sample.player_car_idx is None
        or sample.player_car_idx < 0
    ):
        return None

    variables = frozenset(sample.available_variables)
    capabilities = tuple(
        sorted(
            capability
            for capability, required in CAPABILITY_VARIABLES.items()
            if required.issubset(variables)
        )
    )
    drivers = {driver.car_idx: driver for driver in sample.drivers}
    player_idx = sample.player_car_idx
    flags = _flags(sample)
    session_id = f"iracing:{sample.session_unique_id}:{sample.session_num}"
    return TelemetryFrame(
        source="iracing",
        session_id=session_id,
        sequence=sample.session_tick,
        observed_at=sample.observed_at,
        session_time_s=sample.session_time_s,
        session_phase=_session_phase(sample.session_state, flags),
        session_type=sample.session_type if variables.intersection({
            "LapCompleted", "LapLastLapTime", "LapBestLapTime", "SessionLapsTotal",
            "SessionLapsRemainEx", "SessionTimeRemain", "SessionTimeTotal",
        }) else None,
        session_laps_total=_lap_limit(sample.session_laps_total),
        session_laps_remaining=(
            _lap_limit(sample.session_laps_remaining, zero=True)
            if _lap_limit(sample.session_laps_total) is not None else None
        ),
        session_time_remaining_s=(
            None if (sample.session_time_total_s is not None
                     and sample.session_time_total_s >= 604800)
            else _session_duration(sample.session_time_remaining_s, zero=True)
        ),
        session_time_total_s=_session_duration(sample.session_time_total_s),
        player=PlayerState(
            driver_id=_driver_id(drivers.get(player_idx), player_idx),
            lap_number=_valid_count(sample.lap),
            laps_completed=_valid_count(sample.laps_completed),
            last_lap_time_s=_positive(sample.last_lap_time_s),
            best_lap_time_s=_positive(sample.best_lap_time_s),
            position=_valid_positive_int(sample.player_position),
            speed_mps=_valid_non_negative(sample.speed_mps),
            fuel_l=_valid_non_negative(sample.fuel_l),
            in_pit_lane=bool(sample.on_pit_road),
            car_ahead_distance_m=_valid_non_negative(sample.car_ahead_distance_m),
            car_behind_distance_m=_valid_non_negative(sample.car_behind_distance_m),
        ),
        car=_car_condition(sample),
        track=_track_conditions(sample),
        next_stop=_next_stop(sample),
        on_track=_track_gaps(sample, player_idx),
        fastest_lap=_fastest_lap(sample, player_idx),
        incidents=Incidents(
            driver=_valid_count(sample.driver_incidents),
            team=_valid_count(sample.team_incidents),
            limit=sample.incident_limit,
        ),
        opponents=_opponents(sample, player_idx),
        flags=flags,
        capabilities=capabilities,
        is_replay=bool(sample.is_replay_playing),
    )
