"""Validated application configuration with explicit environment overrides."""

import os
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from race_engineer.core.conversation import (
    DIALOGUE_HISTORY_ENTRIES_PER_TURN,
    MAX_CONVERSATION_HISTORY_TURNS,
)
from race_engineer.tts_metadata import MODEL_RELATIVE


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(ConfigModel):
    data_dir: Path = Path("data")
    database_path: Path = Path("data/race_engineer.sqlite3")


class RuntimeConfig(ConfigModel):
    queue_capacity: int = Field(default=128, ge=1, le=100_000)
    component_timeout_s: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    shutdown_timeout_s: float = Field(default=5.0, gt=0, allow_inf_nan=False)


class LoggingConfig(ConfigModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: Literal["console", "json"] = "console"


class PrivacyConfig(ConfigModel):
    record_raw_telemetry: bool = False
    record_generator_prompts: bool = False
    record_generator_outputs: bool = False
    record_radio_text: bool = False


class HistoryConfig(ConfigModel):
    enabled: bool = True
    retention_days: int = Field(default=30, ge=1, le=3650)


class IracingTelemetryConfig(ConfigModel):
    sample_rate_hz: float = Field(default=10.0, ge=1.0, le=60.0, allow_inf_nan=False)
    reconnect_delay_s: float = Field(default=2.0, ge=0.1, le=60.0, allow_inf_nan=False)
    include_replay: bool = False
    slow_read_warning_s: float = Field(default=0.05, gt=0, le=10.0, allow_inf_nan=False)
    sample_gap_warning_s: float = Field(default=0.25, gt=0, le=60.0, allow_inf_nan=False)


class TelemetryConfig(ConfigModel):
    iracing: IracingTelemetryConfig = IracingTelemetryConfig()


class PolicyContextConfig(ConfigModel):
    event_history_limit: int = Field(default=32, ge=1, le=1_000)
    fuel_trend_laps: int = Field(default=5, ge=1, le=20)
    fuel_increase_reset_l: float = Field(default=0.25, gt=0, le=100, allow_inf_nan=False)
    battle_gap_s: float = Field(default=1.5, gt=0, le=30, allow_inf_nan=False)


class StrictPolicyConfig(ConfigModel):
    max_intents_per_frame: int = Field(default=1, ge=1, le=10)
    routine_cooldown_s: float = Field(default=15.0, ge=0, le=600, allow_inf_nan=False)
    important_cooldown_s: float = Field(default=5.0, ge=0, le=600, allow_inf_nan=False)
    critical_cooldown_s: float = Field(default=0.0, ge=0, le=600, allow_inf_nan=False)
    announce_position_changes: bool = True
    announce_pit_transitions: bool = False
    max_words: int = Field(default=20, ge=1, le=50)
    language: str = Field(default="en", min_length=2, max_length=35)


class PolicyConfig(ConfigModel):
    context: PolicyContextConfig = PolicyContextConfig()
    strict: StrictPolicyConfig = StrictPolicyConfig()


class LanguageConfig(ConfigModel):
    adapter: Literal["deterministic"] = "deterministic"


class TtsConfig(ConfigModel):
    """One local speech backend for replies and automatic announcements."""

    enabled: bool = True
    adapter: Literal["chatterbox"] = "chatterbox"
    python_path: Path = Path("data/tts-chatterbox/runtime/Scripts/python.exe")
    worker_path: Path | None = None
    model_path: Path = Path("data/components") / MODEL_RELATIVE
    model_variant: Literal["v2", "v3"] = "v2"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["auto", "fp32", "bf16"] = "auto"
    fallback_to_cpu: bool = True
    output_device: int | None = Field(default=None, ge=0)
    volume: float = Field(default=0.8, ge=0, le=1, allow_inf_nan=False)
    threads: int = Field(default=4, ge=1, le=16)
    startup_timeout_s: float = Field(default=180, gt=0, le=600, allow_inf_nan=False)
    playback_timeout_s: float = Field(default=120, gt=0, le=600, allow_inf_nan=False)
    shutdown_timeout_s: float = Field(default=5, gt=0, le=30, allow_inf_nan=False)
    queue_capacity: int = Field(default=8, ge=1, le=100)


class ConversationRuntimeConfig(ConfigModel):
    """Machine-local llama.cpp launch policy; never part of a driver profile."""

    mode: Literal["cpu", "gpu", "auto"] = "cpu"
    cpu_executable_path: Path = Path(
        "data/lfm3-prototype/llama-b12088-cpu/llama-server.exe"
    )
    accelerated_executable_path: Path | None = None
    accelerated_backend: Literal["cuda", "vulkan", "hip", "metal", "sycl"] | None = None
    device: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    model_path: Path = Path("data/dialogue-comparison/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf")
    runtime_revision: str = Field(
        default="b12088", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.+-]+$"
    )
    model_revision: str = Field(
        default="eb599d408350ea2bb60452cb86be7c7b2fc28227",
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_.+-]+$",
    )
    quantization: str = Field(
        default="Q4_K_M", min_length=1, max_length=50, pattern=r"^[A-Za-z0-9_.+-]+$"
    )
    threads: int = Field(default=8, ge=1, le=64)
    context_size: int = Field(default=8192, ge=512, le=131_072)
    parallel: int = Field(default=1, ge=1, le=16)
    gpu_layers: int = Field(default=-1, ge=-1, le=10_000)
    # None preserves the runtime/model template defaults; explicit for model trials.
    enable_thinking: bool | None = None
    fallback_to_cpu: bool = True
    reuse_external_server: bool = True
    probe_timeout_s: float = Field(default=5, gt=0, le=30, allow_inf_nan=False)
    startup_timeout_s: float = Field(default=120, gt=0, le=600, allow_inf_nan=False)
    shutdown_timeout_s: float = Field(default=5, gt=0, le=30, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_accelerated_runtime(self) -> "ConversationRuntimeConfig":
        path_fields = (self.accelerated_executable_path, self.accelerated_backend)
        if (path_fields[0] is None) != (path_fields[1] is None):
            raise ValueError(
                "accelerated_executable_path and accelerated_backend must be set together"
            )
        if self.device is not None and self.accelerated_executable_path is None:
            raise ValueError("device requires an accelerated runtime")
        return self


class ReplyBudgetConfig(ConfigModel):
    """How long the driver waits for an answer, by where the dialogue model runs.

    "Stand by" plays after `stand_by_s`. At `limit_s` the turn gives up on the model.
    A late answer is still worth hearing: its numbers are re-read just before speaking.
    Measured on an RTX 5080 desktop: GPU answers 0.2-0.4 s, but over 10 s in one live
    session; CPU 1.3-5.5 s warm, 19.3 s for a session's first, uncached question.
    """

    gpu_stand_by_s: float = Field(default=4.0, gt=0, le=60, allow_inf_nan=False)
    gpu_limit_s: float = Field(default=25.0, gt=0, le=120, allow_inf_nan=False)
    cpu_stand_by_s: float = Field(default=6.0, gt=0, le=60, allow_inf_nan=False)
    cpu_limit_s: float = Field(default=30.0, gt=0, le=120, allow_inf_nan=False)

    @model_validator(mode="after")
    def stand_by_before_limit(self) -> "ReplyBudgetConfig":
        if self.gpu_stand_by_s >= self.gpu_limit_s or self.cpu_stand_by_s >= self.cpu_limit_s:
            raise ValueError("stand_by_s must be shorter than limit_s")
        return self

    def for_mode(self, mode: str) -> tuple[float, float]:
        """(stand_by_s, limit_s); anything but a GPU server gets the CPU budget."""
        if mode == "gpu":
            return self.gpu_stand_by_s, self.gpu_limit_s
        return self.cpu_stand_by_s, self.cpu_limit_s


class ConversationConfig(ConfigModel):
    adapter: Literal["llama-cpp"] = "llama-cpp"
    context_planner: Literal[
        "qwen-context-v5", "qwen-context-v6", "qwen-context-v7", "qwen-context-v8",
        "lfm3-native-v1", "ministral-native-v1",
    ] = "ministral-native-v1"
    model: str = Field(
        default="mistralai/Ministral-3-3B-Instruct-2512",
        min_length=1,
        max_length=200,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/+-]*$",
    )
    # The adapter connects only to literal 127.0.0.1, never a remote host or proxy.
    port: int = Field(default=8092, ge=1, le=65535)
    # One model request; reply_budget limits the whole answer.
    timeout_s: float = Field(default=25.0, gt=0, le=120, allow_inf_nan=False)
    history_turns: int = Field(default=6, ge=0, le=MAX_CONVERSATION_HISTORY_TURNS)
    max_snapshot_age_s: float = Field(default=3.0, gt=0, le=30, allow_inf_nan=False)
    # Queueing and speech preparation have their own budget; telemetry must still be fresh.
    reply_delivery_timeout_s: float = Field(default=15.0, gt=0, le=120, allow_inf_nan=False)
    reply_budget: ReplyBudgetConfig = ReplyBudgetConfig()
    default_language: Literal["en", "tr"] = "en"
    runtime: ConversationRuntimeConfig = ConversationRuntimeConfig()

    @property
    def history_entry_limit(self) -> int:
        """Translate configured exchanges to the flat Context/Core dialogue contract."""

        return self.history_turns * DIALOGUE_HISTORY_ENTRIES_PER_TURN


class PttBindingConfig(ConfigModel):
    """One digital control used as a hold-to-talk switch."""

    kind: Literal["keyboard", "mouse", "joystick"] = "keyboard"
    code: int = Field(default=0x77, ge=0, le=511)
    label: str = Field(default="F8", min_length=1, max_length=200, pattern=r"^[^\x00-\x1f]+$")
    control: Literal["button", "hat"] = "button"
    hat_value: tuple[Literal[-1, 0, 1], Literal[-1, 0, 1]] | None = None
    device_guid: str | None = Field(default=None, pattern=r"^[0-9A-Fa-f]{32}$")
    device_name: str | None = Field(
        default=None, min_length=1, max_length=200, pattern=r"^[^\x00-\x1f]+$"
    )
    device_index: int | None = Field(default=None, ge=0, le=255)

    @model_validator(mode="after")
    def validate_device_scope(self) -> "PttBindingConfig":
        device_fields = (self.device_guid, self.device_name, self.device_index)
        if self.kind == "joystick":
            if any(value is None for value in device_fields):
                raise ValueError("joystick bindings require device identity")
        elif any(value is not None for value in device_fields):
            raise ValueError("keyboard and mouse bindings cannot name a joystick")
        if self.control == "hat":
            if self.kind != "joystick" or self.hat_value in {None, (0, 0)}:
                raise ValueError("hat bindings require a non-neutral joystick hat direction")
        elif self.hat_value is not None:
            raise ValueError("button bindings cannot carry a hat direction")
        if self.kind in {"keyboard", "mouse"} and not 1 <= self.code <= 0xFF:
            raise ValueError("Windows keyboard and mouse codes must fit in one byte")
        if self.kind == "mouse" and self.code not in {0x01, 0x02, 0x04, 0x05, 0x06}:
            raise ValueError("unsupported mouse button")
        return self


class SttConfig(ConfigModel):
    adapter: Literal["qwen3-asr"] = "qwen3-asr"
    python_path: Path = Path("data/stt-prototype/runtime/Scripts/python.exe")
    worker_path: Path | None = None
    model_path: Path = Path("data/stt-prototype/Qwen3-ASR-0.6B-hf")
    device: Literal["cpu", "cuda"] = "cpu"
    threads: int = Field(default=8, ge=1, le=32)
    language: Literal["auto", "en", "tr"] = "auto"
    startup_timeout_s: float = Field(default=120, gt=0, le=600, allow_inf_nan=False)
    timeout_s: float = Field(default=45, gt=0, le=180, allow_inf_nan=False)
    input_device: int | None = Field(default=None, ge=0)
    sample_rate_hz: Literal[16000, 44100, 48000] = 16000
    ptt_key: str = Field(default="F8", pattern=r"^(F([1-9]|1[0-9]|2[0-4])|SPACE|RCTRL|RALT)$")
    # When absent, ptt_key remains the backwards-compatible source of truth.
    ptt_binding: PttBindingConfig | None = None
    max_capture_s: float = Field(default=15, ge=1, le=30, allow_inf_nan=False)
    min_capture_s: float = Field(default=0.2, ge=0.05, le=1, allow_inf_nan=False)
    silence_threshold_dbfs: float = Field(default=-42, ge=-80, le=-10, allow_inf_nan=False)


class AppConfig(ConfigModel):
    config_version: Literal["app-config.v1"] = "app-config.v1"
    paths: PathsConfig = PathsConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    logging: LoggingConfig = LoggingConfig()
    privacy: PrivacyConfig = PrivacyConfig()
    history: HistoryConfig = HistoryConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    policy: PolicyConfig = PolicyConfig()
    language: LanguageConfig = LanguageConfig()
    tts: TtsConfig = TtsConfig()
    conversation: ConversationConfig = ConversationConfig()
    stt: SttConfig = SttConfig()


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"expected a boolean value, received {value!r}")


def _set_nested(data: dict[str, Any], section: str, key: str, value: object) -> None:
    nested = data.setdefault(section, {})
    if not isinstance(nested, dict):
        raise ValueError(f"configuration section {section!r} must be a table")
    nested[key] = value


def load_config(
    path: Path,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load TOML and apply the deliberately small public environment surface."""

    with path.open("rb") as stream:
        raw: dict[str, Any] = tomllib.load(stream)

    env = os.environ if environ is None else environ
    overrides: tuple[tuple[str, str, str, Callable[[str], object]], ...] = (
        ("RACE_ENGINEER_LOG_LEVEL", "logging", "level", str),
        ("RACE_ENGINEER_LOG_FORMAT", "logging", "format", str),
        ("RACE_ENGINEER_DATABASE_PATH", "paths", "database_path", Path),
        (
            "RACE_ENGINEER_RECORD_RAW_TELEMETRY",
            "privacy",
            "record_raw_telemetry",
            _parse_bool,
        ),
    )
    for environment_name, section, key, converter in overrides:
        if environment_name in env:
            converted = converter(env[environment_name])
            _set_nested(raw, section, key, converted)

    return AppConfig.model_validate(raw)
