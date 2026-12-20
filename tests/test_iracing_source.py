from types import SimpleNamespace

import pytest

from race_engineer.telemetry.iracing.source import PyIrSdkSource, _incident_limit, _spoken_name


class FakeSdk:
    def __init__(self) -> None:
        self.is_connected = True
        self.session_info_update = 7
        self.var_headers_names = [
            "SessionUniqueID",
            "SessionNum",
            "SessionTick",
            "SessionTime",
            "PlayerCarIdx",
            "Speed",
            "CarIdxEstTime",
            "CarIdxOnPitRoad",
        ]
        self.values: dict[str, object] = {
            "SessionUniqueID": 123,
            "SessionNum": 1,
            "SessionTick": 9,
            "SessionTime": 4.5,
            "PlayerCarIdx": 0,
            "Speed": 12.5,
            "CarIdxEstTime": [41.5],
            "CarIdxOnPitRoad": [False],
            "DriverInfo": {
                "DriverTires": [
                    {"TireIndex": 1, "TireCompoundType": "Wet"},
                    {"TireIndex": 0, "TireCompoundType": "Hard"},
                ],
                "Drivers": [
                    {
                        "CarIdx": 0,
                        "UserID": 99,
                        "UserName": "Must Not Be Retained",
                        "CarIsPaceCar": 0,
                        "CarClassEstLapTime": 92.6,
                    }
                ]
            },
            "WeekendInfo": {"WeekendOptions": {"IncidentLimit": 25}},
            "SessionInfo": {"Sessions": [{"SessionNum": 1, "SessionType": "Race"}]},
        }
        self.freeze_calls = 0
        self.unfreeze_calls = 0
        self.shutdown_calls = 0

    def startup(self) -> bool:
        return True

    def freeze_var_buffer_latest(self) -> None:
        self.freeze_calls += 1

    def unfreeze_var_buffer_latest(self) -> None:
        self.unfreeze_calls += 1

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def test_sdk_source_freezes_sample_and_never_writes_out_personal_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    monkeypatch.setattr(
        "race_engineer.telemetry.iracing.source.importlib.import_module",
        lambda name: SimpleNamespace(IRSDK=lambda: sdk),
    )
    source = PyIrSdkSource()
    assert source.connect() is True

    result = source.read()
    sample = result.sample
    assert sample.session_unique_id == 123
    assert sample.speed_mps == 12.5
    assert sample.session_type == "Race"
    assert sample.drivers[0].user_id == 99
    assert sample.tyre_compound_names == ("Hard", "Wet")
    assert sample.incident_limit == 25
    assert sample.drivers[0].class_lap_s == 92.6
    assert sample.car_idx_est_time_s == (41.5,)
    assert sample.car_idx_on_pit_road == (False,)
    assert sample.car_idx_surface == ()  # Not offered by this fake car.
    assert sample.tyre_tread == ()  # Not offered by this fake car.
    # The name is there for the spoken answer, and goes into no recording or log.
    assert sample.drivers[0].name == "Must Not Be Retained"
    assert "Retained" not in sample.model_dump_json() + repr(sample)
    assert sdk.freeze_calls == sdk.unfreeze_calls == 1
    assert result.metrics.metadata_refreshed is True
    assert result.metrics.total_ms >= 0

    second_result = source.read()
    assert second_result.metrics.metadata_refreshed is False

    source.close()
    assert sdk.shutdown_calls == 1


def test_sdk_source_unfreezes_buffer_when_read_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = FakeSdk()
    del sdk.values["Speed"]
    monkeypatch.setattr(
        "race_engineer.telemetry.iracing.source.importlib.import_module",
        lambda name: SimpleNamespace(IRSDK=lambda: sdk),
    )
    source = PyIrSdkSource()
    with pytest.raises(KeyError):
        source.read()
    assert sdk.freeze_calls == sdk.unfreeze_calls == 1


@pytest.mark.parametrize("value,expected", [
    (25, 25), ("unlimited", "unlimited"), (0, None), ("", None), (None, None),
])
def test_incident_limit_keeps_unlimited_apart_from_unknown(value: object, expected: object) -> None:
    assert _incident_limit({"WeekendOptions": {"IncidentLimit": value}}) == expected
    assert _incident_limit({}) is None


@pytest.mark.parametrize("value,expected", [
    ("John Smith4", "John Smith"),
    ("Zoë  O'Neil-Çelik Jr.", "Zoë O'Neil-Çelik Jr."),
    ('Ann "{{gap}}" <b>', "Ann gap b"),
    ("42", None), ("", None), (None, None),
])
def test_driver_names_are_cleaned_for_speech(value: object, expected: object) -> None:
    assert _spoken_name(value) == expected
