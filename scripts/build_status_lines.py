"""Record the radio status lines once in the engineer's voice.

Each line is synthesized, trimmed and checked twice before it is kept: it must not run
past what its words justify, and speech recognition must hear exactly its words. That
catches Chatterbox adding or repeating words. Takes are seeded, so a re-render with the
same voice gives the same audio.

Run with the source Chatterbox runtime; a CUDA GPU makes it take a minute or two:

    data\\tts-chatterbox\\runtime\\Scripts\\python.exe scripts\\build_status_lines.py

Re-render whenever a line's wording or the voice changes: a test fails until you do.
`--only LINE` records just that line and keeps every other recording as it is, since GPU
synthesis can vary and the kept takes are the ones a person listened to.
"""

import argparse
import asyncio
import difflib
import hashlib
import importlib
import json
import re
import threading
import unicodedata
import wave
from math import gcd
from pathlib import Path
from typing import Any

from race_engineer.config import load_config
from race_engineer.conversation.status_lines import STATUS_LINES, STATUS_MANIFEST, status_asset
from race_engineer.core.speech_input import AudioClip
from race_engineer.stt.qwen import QwenSpeechRecognizer
from race_engineer.tts.chatterbox_worker import SpeakRequest, load_model, synthesize_pcm
from race_engineer.tts_metadata import CHATTERBOX_VERSION, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/race_engineer/stt/assets"
RATE = 48_000
_PAD_S = 0.06
_FADE_S = 0.01


def words(text: str) -> list[str]:
    """Compare spoken words, not punctuation, case or accents."""
    plain = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    plain = "".join(c for c in plain if not unicodedata.combining(c)).replace("'", "")
    return re.findall(r"[a-z0-9]+", plain)


def similarity(heard: str, text: str) -> float:
    """1.0 for the same words; 0.0 when a word was added or dropped."""
    got, want = words(heard), words(text)
    if len(got) != len(want):
        return 0.0
    return difflib.SequenceMatcher(None, " ".join(got), " ".join(want)).ratio()


def same_words(heard: str, text: str) -> bool:
    """Exactly as many words, spelled close enough: "miss" for "missed" passes."""
    return similarity(heard, text) >= 0.85


def length_bound_s(text: str, language: str) -> float:
    """The most audio a line's words justify. Turkish is spoken more slowly."""
    return len(text.split()) * (0.9 if language == "tr" else 0.6) + 1.0


def trimmed_48k(pcm: bytes, rate: int) -> Any:
    """Cut leading and trailing silence, fade the edges and resample to the cue rate."""
    numpy = importlib.import_module("numpy")
    signal = importlib.import_module("scipy.signal")
    samples = numpy.frombuffer(pcm, "<i2").astype(numpy.float64) / 32768
    loud = numpy.flatnonzero(numpy.abs(samples) > 0.02 * numpy.abs(samples).max())
    pad = round(rate * _PAD_S)
    samples = samples[max(loud[0] - pad, 0) : loud[-1] + pad]
    divisor = gcd(RATE, rate)
    samples = signal.resample_poly(samples, RATE // divisor, rate // divisor)
    fade = round(RATE * _FADE_S)
    ramp = numpy.linspace(0, 1, fade)
    samples[:fade] *= ramp
    samples[-fade:] *= ramp[::-1]
    return numpy.rint(numpy.clip(samples, -1, 1) * 32767).astype("<i2")


def write_wav(path: Path, samples: Any) -> bytes:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(samples.tobytes())
    return path.read_bytes()


async def render(takes: int, only: set[str] | None = None) -> int:
    torch = importlib.import_module("torch")
    config = load_config(ROOT / "config/default.toml")
    tts, stt = config.tts, config.stt
    model, device, warning = load_model(
        ROOT / tts.model_path, "auto", True, tts.threads, precision=tts.precision
    )
    print(f"Voice loaded on {device}. {warning or ''}".strip(), flush=True)
    # One recognizer per language: guessing the language fails on short Turkish lines.
    recognizers = {
        language: QwenSpeechRecognizer(
            stt.model_copy(
                update={
                    "python_path": ROOT / stt.python_path,
                    "model_path": ROOT / stt.model_path,
                    "language": language,
                }
            )
        )
        for language in ("en", "tr")
    }
    kept = {}
    if only:
        old = json.loads((ASSETS / STATUS_MANIFEST).read_text(encoding="utf-8"))
        kept = {(entry["line"], entry["language"]): entry for entry in old["lines"]}
    records, failed = [], []
    try:
        for line, texts in STATUS_LINES.items():
            for language, text in texts.items():
                if only and line not in only:
                    if (line, language) not in kept:
                        failed.append(f"{line}/{language} (no recording to keep)")
                    else:
                        records.append(kept[line, language])
                    continue
                bound = length_bound_s(text, language)
                best: tuple[float, float, int, Any] | None = None
                # Keep the take recognition hears closest to the words, then the shortest:
                # a slow take may hide a short tail.
                for take in range(takes):
                    torch.manual_seed(take)
                    pcm, rate = synthesize_pcm(
                        model,
                        SpeakRequest(id=1, text=text, language=language, play_audio=False),
                        threading.Event(),
                        1.0,
                    )
                    samples = trimmed_48k(pcm, rate)
                    duration = len(samples) / RATE
                    heard = await recognizers[language].transcribe(
                        AudioClip(samples.tobytes(), RATE)
                    )
                    result = f"{line}/{language} take {take}: {duration:.2f} s, '{heard.text}'"
                    if duration > bound or not same_words(heard.text or "", text):
                        print(f"  rejected {result}", flush=True)
                        continue
                    print(f"  clean {result}", flush=True)
                    rank = (-similarity(heard.text or "", text), duration)
                    if best is None or rank < best[:2]:
                        best = (*rank, take, samples)
                if best is None:
                    failed.append(f"{line}/{language}")
                    continue
                _, duration, take, samples = best
                name = status_asset(line, language)
                body = write_wav(ASSETS / name, samples)
                records.append({
                    "line": line, "language": language, "text": text, "file": name,
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "duration_s": round(duration, 3), "take": take,
                })
                print(f"kept {line}/{language} take {take}: {duration:.2f} s", flush=True)
    finally:
        for recognizer in recognizers.values():
            await recognizer.aclose()
    if failed:
        print(f"No clean take for: {', '.join(failed)}. Retry with more --takes.")
        return 1
    manifest = {
        "schema_version": "pitward-status-lines.v1",
        "voice": {
            "chatterbox": CHATTERBOX_VERSION,
            "model_revision": MODEL_REVISION,
            "model_variant": tts.model_variant,
        },
        "lines": records,
    }
    (ASSETS / STATUS_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(f"Wrote {len(records)} status lines to {ASSETS}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--takes", type=int, default=8, help="attempts per line")
    parser.add_argument(
        "--only", action="append", choices=sorted(STATUS_LINES), help="record just this line"
    )
    arguments = parser.parse_args()
    return asyncio.run(render(arguments.takes, set(arguments.only or ())))


if __name__ == "__main__":
    raise SystemExit(main())
