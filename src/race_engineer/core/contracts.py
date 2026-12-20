"""Versioned, simulator-independent domain contracts."""

import json
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

from race_engineer.core.enums import (
    EventType,
    InterruptionPolicy,
    MessageCategory,
    PlaybackStatus,
    PolicyDecisionOutcome,
    PolicyDecisionReason,
    PreferenceScope,
    PreferenceSource,
    RaceFlag,
    SessionPhase,
    Tone,
    Urgency,
)

NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Priority = Annotated[int, Field(ge=0, le=100)]


def _normalize_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_normalize_utc)]


class ContractModel(BaseModel):
    """Base for immutable contracts that reject accidental schema drift."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PlayerState(ContractModel):
    driver_id: str = Field(min_length=1)
    lap_number: int | None = Field(default=None, ge=0)
    laps_completed: int | None = Field(default=None, ge=0)
    last_lap_time_s: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    best_lap_time_s: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    position: int | None = Field(default=None, ge=1)
    speed_mps: NonNegativeFloat | None = None
    fuel_l: NonNegativeFloat | None = None
    in_pit_lane: bool = False
    car_ahead_distance_m: NonNegativeFloat | None = None
    car_behind_distance_m: NonNegativeFloat | None = None


class CarCondition(ContractModel):
    """What the simulator reports about the player's car. None means not reported."""

    repairs: Literal["none", "optional", "required"] | None = None
    # Known only in the pits: the simulator leaves them at zero on track, damaged or not.
    required_repair_s: NonNegativeFloat | None = None
    optional_repair_s: NonNegativeFloat | None = None
    engine_warnings: tuple[str, ...] | None = None
    tyre_compound: str | None = None
    # Percent of tread left, front left, front right, rear left, rear right. The simulator
    # measures it only in the pits, so it is as old as the last pit visit.
    tread_at_last_pit_visit: tuple[Percent, Percent, Percent, Percent] | None = None


class TrackConditions(ContractModel):
    """Track and weather now, never a forecast. None means not reported."""

    wetness: (
        Literal[
            "dry",
            "mostly dry",
            "very lightly wet",
            "lightly wet",
            "moderately wet",
            "very wet",
            "extremely wet",
        ]
        | None
    ) = None
    wet_tyres_allowed: bool | None = None
    raining: bool | None = None
    track_temp_c: Annotated[float, Field(allow_inf_nan=False)] | None = None
    air_temp_c: Annotated[float, Field(allow_inf_nan=False)] | None = None


class Incidents(ContractModel):
    """Incident points this session. The limit counts the whole team's points."""

    driver: int | None = Field(default=None, ge=0)
    team: int | None = Field(default=None, ge=0)
    limit: Annotated[int, Field(gt=0)] | Literal["unlimited"] | None = None


class NextStopService(ContractModel):
    """What the driver has ticked for the next stop. Pitward only reads it."""

    fuel_l: NonNegativeFloat = 0
    # Front left, front right, rear left, rear right.
    tyres: tuple[bool, bool, bool, bool] = (False, False, False, False)
    tyre_compound: str | None = None
    fast_repair: bool = False
    tearoff: bool = False


class OpponentState(ContractModel):
    driver_id: str = Field(min_length=1)
    position: int | None = Field(default=None, ge=1)
    lap_number: int | None = Field(default=None, ge=0)
    gap_to_player_s: float | None = Field(default=None, allow_inf_nan=False)


class TrackGaps(ContractModel):
    """Seconds to the nearest car on the road, whatever its lap or position.

    "clear" means no car within half a lap; None means the simulator did not say.
    """

    ahead_s: Annotated[float, Field(ge=0, allow_inf_nan=False)] | Literal["clear"] | None = None
    behind_s: Annotated[float, Field(ge=0, allow_inf_nan=False)] | Literal["clear"] | None = None


class FastestLap(ContractModel):
    """The best lap anyone has set this session."""

    time_s: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    by_player: bool
    # Only for the spoken answer: never part of a recording, fixture or log line.
    driver: str | None = Field(default=None, exclude=True, repr=False)


class TelemetryFrame(ContractModel):
    schema_version: Literal["telemetry-frame.v1"] = "telemetry-frame.v1"
    source: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    observed_at: UtcDatetime
    session_time_s: NonNegativeFloat
    session_phase: SessionPhase = SessionPhase.UNKNOWN
    session_type: str | None = None
    session_laps_total: int | None = Field(default=None, gt=0, lt=32767)
    session_laps_remaining: int | None = Field(default=None, ge=0, lt=32767)
    session_time_remaining_s: Annotated[float, Field(ge=0, lt=604800)] | None = None
    session_time_total_s: Annotated[float, Field(gt=0, lt=604800)] | None = None
    player: PlayerState
    car: CarCondition = CarCondition()
    track: TrackConditions = TrackConditions()
    incidents: Incidents = Incidents()
    next_stop: NextStopService | None = None
    on_track: TrackGaps = TrackGaps()
    # "none" means nobody has set a lap yet; None means the simulator did not say.
    fastest_lap: FastestLap | Literal["none"] | None = None
    opponents: tuple[OpponentState, ...] = ()
    flags: tuple[RaceFlag, ...] = ()
    capabilities: tuple[str, ...] = ()
    is_replay: bool = False

    @model_validator(mode="after")
    def validate_ordered_sets(self) -> "TelemetryFrame":
        for name, values in (("flags", self.flags), ("capabilities", self.capabilities)):
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must not contain duplicates")
        if tuple(sorted(self.capabilities)) != self.capabilities:
            raise ValueError("capabilities must be sorted for deterministic serialization")
        return self


class RaceEvent(ContractModel):
    schema_version: Literal["race-event.v1"] = "race-event.v1"
    event_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    source_sequence: int = Field(ge=0)
    occurred_at: UtcDatetime
    event_type: EventType
    facts: dict[str, JsonValue] = Field(default_factory=dict)
    confidence: Confidence = 1.0
    urgency: Urgency = Urgency.ROUTINE
    expires_at: UtcDatetime | None = None

    @model_validator(mode="after")
    def validate_expiry(self) -> "RaceEvent":
        if self.expires_at is not None and self.expires_at <= self.occurred_at:
            raise ValueError("expires_at must be later than occurred_at")
        return self


class RaceContext(ContractModel):
    schema_version: Literal["race-context.v1"] = "race-context.v1"
    frame: TelemetryFrame
    recent_events: tuple[RaceEvent, ...] = ()
    stint_lap: int | None = Field(default=None, ge=0)
    fuel_trend_l_per_lap: NonNegativeFloat | None = None
    gap_ahead_s: float | None = Field(default=None, allow_inf_nan=False)
    gap_behind_s: float | None = Field(default=None, allow_inf_nan=False)
    battle_state: str | None = None

    @model_validator(mode="after")
    def validate_session_consistency(self) -> "RaceContext":
        if any(event.session_id != self.frame.session_id for event in self.recent_events):
            raise ValueError("all recent events must belong to the frame session")
        return self


class CandidateMessage(ContractModel):
    schema_version: Literal["candidate-message.v1"] = "candidate-message.v1"
    candidate_id: str = Field(min_length=1)
    category: MessageCategory
    facts: dict[str, JsonValue] = Field(default_factory=dict)
    base_priority: Priority
    created_at: UtcDatetime
    expires_at: UtcDatetime
    interruptible: bool = True

    @model_validator(mode="after")
    def validate_expiry(self) -> "CandidateMessage":
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be later than created_at")
        return self


class PolicyDecision(ContractModel):
    schema_version: Literal["policy-decision.v1"] = "policy-decision.v1"
    decision_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    source_sequence: int = Field(ge=0)
    decided_at: UtcDatetime
    outcome: PolicyDecisionOutcome
    reason: PolicyDecisionReason
    priority: Priority
    intent_id: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> "PolicyDecision":
        approved = self.outcome is PolicyDecisionOutcome.APPROVED
        if approved and self.reason is not PolicyDecisionReason.APPROVED:
            raise ValueError("approved policy decisions require the approved reason")
        if not approved and self.reason is PolicyDecisionReason.APPROVED:
            raise ValueError("suppressed policy decisions require a suppression reason")
        if approved and self.intent_id is None:
            raise ValueError("approved policy decisions require an intent ID")
        if not approved and self.intent_id is not None:
            raise ValueError("suppressed policy decisions cannot reference an intent")
        return self


class SpeechIntent(ContractModel):
    schema_version: Literal["speech-intent.v1"] = "speech-intent.v1"
    intent_id: str = Field(min_length=1)
    category: MessageCategory
    facts: dict[str, JsonValue] = Field(default_factory=dict)
    priority: Priority
    tone: Tone = Tone.NEUTRAL
    max_words: int = Field(default=20, ge=1, le=50)
    deadline: UtcDatetime
    interruption_policy: InterruptionPolicy = InterruptionPolicy.NEVER
    critical_template: str | None = None
    language: str = Field(default="en", min_length=2, max_length=35)


class Utterance(ContractModel):
    schema_version: Literal["utterance.v1"] = "utterance.v1"
    intent_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=500)
    pronunciation_hints: dict[str, str] = Field(default_factory=dict)
    generator_metadata: dict[str, JsonValue] = Field(default_factory=dict)


class PreferenceCommand(ContractModel):
    schema_version: Literal["preference-command.v1"] = "preference-command.v1"
    command_id: str = Field(min_length=1)
    setting: str = Field(min_length=1)
    value: JsonValue
    source: PreferenceSource
    timestamp: UtcDatetime
    scope: PreferenceScope


class PlaybackResult(ContractModel):
    schema_version: Literal["playback-result.v1"] = "playback-result.v1"
    intent_id: str = Field(min_length=1)
    status: PlaybackStatus
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_timing(self) -> "PlaybackResult":
        if (
            self.started_at is not None
            and self.finished_at is not None
            and self.finished_at < self.started_at
        ):
            raise ValueError("finished_at must not be earlier than started_at")
        return self


def canonical_json(model: ContractModel) -> str:
    """Serialize a contract deterministically for snapshots and decision logs."""

    return json.dumps(
        model.model_dump(mode="json", exclude_none=False, by_alias=True),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
