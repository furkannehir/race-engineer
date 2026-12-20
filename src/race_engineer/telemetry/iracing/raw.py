"""Privacy-safe, replayable representation of the selected iRacing SDK fields."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from race_engineer.core.contracts import ContractModel, UtcDatetime


class IracingDriverMetadata(ContractModel):
    car_idx: int = Field(ge=0)
    user_id: int | None = Field(default=None, ge=0)
    is_pace_car: bool = False
    # Kept in memory for the spoken answer, never written out with a sample.
    name: str | None = Field(default=None, exclude=True, repr=False)
    class_lap_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class IracingRawSample(ContractModel):
    schema_version: Literal["iracing-raw-sample.v1"] = "iracing-raw-sample.v1"
    observed_at: UtcDatetime
    available_variables: tuple[str, ...]
    session_unique_id: int | None = None
    session_num: int | None = None
    session_tick: int | None = Field(default=None, ge=0)
    session_time_s: float | None = Field(default=None, allow_inf_nan=False)
    session_state: int | None = None
    session_flags: int | None = Field(default=None, ge=0)
    session_type: str | None = None
    is_replay_playing: bool | None = None
    player_car_idx: int | None = None
    lap: int | None = None
    laps_completed: int | None = None
    last_lap_time_s: float | None = Field(default=None, allow_inf_nan=False)
    best_lap_time_s: float | None = Field(default=None, allow_inf_nan=False)
    session_laps_total: int | None = None
    session_laps_remaining: int | None = None
    session_time_remaining_s: float | None = Field(default=None, allow_inf_nan=False)
    session_time_total_s: float | None = Field(default=None, allow_inf_nan=False)
    player_position: int | None = None
    speed_mps: float | None = Field(default=None, allow_inf_nan=False)
    fuel_l: float | None = Field(default=None, allow_inf_nan=False)
    on_pit_road: bool | None = None
    engine_warnings: int | None = Field(default=None, ge=0)
    required_repair_s: float | None = Field(default=None, allow_inf_nan=False)
    optional_repair_s: float | None = Field(default=None, allow_inf_nan=False)
    tyre_compound: int | None = None
    tyre_compound_names: tuple[str, ...] = ()
    tyre_tread: tuple[float, ...] = ()
    track_wetness: int | None = None
    declared_wet: bool | None = None
    precipitation: float | None = Field(default=None, allow_inf_nan=False)
    track_temp_c: float | None = Field(default=None, allow_inf_nan=False)
    air_temp_c: float | None = Field(default=None, allow_inf_nan=False)
    driver_incidents: int | None = None
    team_incidents: int | None = None
    incident_limit: int | Literal["unlimited"] | None = None
    pit_service_flags: int | None = Field(default=None, ge=0)
    pit_service_fuel_l: float | None = Field(default=None, allow_inf_nan=False)
    pit_service_tyre_compound: int | None = None
    car_ahead_distance_m: float | None = Field(default=None, allow_inf_nan=False)
    car_behind_distance_m: float | None = Field(default=None, allow_inf_nan=False)
    car_idx_positions: tuple[int, ...] = ()
    car_idx_laps_completed: tuple[int, ...] = ()
    car_idx_f2_time_s: tuple[float, ...] = ()
    car_idx_lap_fraction: tuple[float, ...] = ()
    car_idx_best_lap_s: tuple[float, ...] = ()
    car_idx_est_time_s: tuple[float, ...] = ()
    car_idx_surface: tuple[int, ...] = ()
    car_idx_on_pit_road: tuple[bool, ...] = ()
    drivers: tuple[IracingDriverMetadata, ...] = ()


def load_raw_samples(path: Path) -> tuple[IracingRawSample, ...]:
    samples: list[IracingRawSample] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            samples.append(IracingRawSample.model_validate_json(line))
        except ValueError as error:
            raise ValueError(f"invalid {path.name}:{line_number}: {error}") from error
    return tuple(samples)
