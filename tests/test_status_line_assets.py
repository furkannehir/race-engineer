import hashlib
import json
import wave
from pathlib import Path

from race_engineer.conversation.status_lines import STATUS_LINES, STATUS_MANIFEST, status_asset
from race_engineer.tts_metadata import CHATTERBOX_VERSION, MODEL_REVISION

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "src/race_engineer/stt/assets"


def test_every_status_line_is_recorded_with_its_current_wording_and_voice():
    manifest = json.loads((ASSETS / STATUS_MANIFEST).read_text(encoding="utf-8"))
    # A changed voice or wording needs a re-render: scripts/build_status_lines.py.
    assert manifest["voice"] == {
        "chatterbox": CHATTERBOX_VERSION, "model_revision": MODEL_REVISION, "model_variant": "v2",
    }
    recorded = {(entry["line"], entry["language"]): entry for entry in manifest["lines"]}
    expected = {
        (line, language): text
        for line, texts in STATUS_LINES.items()
        for language, text in texts.items()
    }
    assert set(recorded) == set(expected)
    for key, text in expected.items():
        entry = recorded[key]
        path = ASSETS / status_asset(*key)
        assert entry["text"] == text and entry["file"] == path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        with wave.open(str(path), "rb") as stream:
            assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (
                1, 2, 48_000
            )
            assert 0 < stream.getnframes() <= 48_000 * 5


def test_installed_builds_package_the_status_lines():
    spec = (ROOT / "packaging/Pitward.spec").read_text(encoding="utf-8")
    assert '"race_engineer/stt/assets/status-*.wav"' in spec
