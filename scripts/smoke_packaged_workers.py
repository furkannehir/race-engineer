"""Load packaged speech workers against local development models without playing audio."""

import argparse
import asyncio
import math
import struct
from pathlib import Path

from race_engineer.config import load_config
from race_engineer.core.contracts import Utterance
from race_engineer.core.conversation import ConversationReply
from race_engineer.core.enums import PlaybackStatus
from race_engineer.core.speech_input import AudioClip
from race_engineer.stt.qwen import QwenSpeechRecognizer
from race_engineer.tts.chatterbox import ChatterboxAnnouncementEngine, ChatterboxSpeechBackend


async def smoke(
    package: Path,
    config_path: Path,
    *,
    stt: bool,
    tts: bool,
    tts_worker: Path | None = None,
    require_cuda: bool = False,
) -> None:
    config = load_config(config_path)
    if stt:
        recognizer = QwenSpeechRecognizer(
            config.stt.model_copy(
                update={
                    "worker_path": package / "workers/PitwardSTTWorker/PitwardSTTWorker.exe",
                    "startup_timeout_s": 300.0,
                }
            )
        )
        try:
            sample_rate = 16_000
            pcm = bytearray(sample_rate * 2)
            for index in range(sample_rate):
                sample = int(math.sin(2 * math.pi * 440 * index / sample_rate) * 3_000)
                struct.pack_into("<h", pcm, index * 2, sample)
            result = await recognizer.transcribe(AudioClip(bytes(pcm), sample_rate))
            print(f"Packaged STT worker completed inference ({result.status}).")
        finally:
            await recognizer.aclose()
    if tts:
        speaker = ChatterboxSpeechBackend(
            config.tts.model_copy(
                update={
                    "worker_path": tts_worker
                    or package / "workers/PitwardTTSWorker/PitwardTTSWorker.exe",
                    "startup_timeout_s": 180.0,
                    # Otherwise a broken CUDA worker would pass by speaking on CPU.
                    **({"device": "cuda", "fallback_to_cpu": False} if require_cuda else {}),
                }
            )
        )
        try:
            await speaker.start()
            print(f"Packaged TTS worker runs on {speaker.effective_device}.")
            pid = speaker.worker_pid
            automatic = ChatterboxAnnouncementEngine(speaker)
            for language, text in (("en", "Radio check."), ("tr", "Telsiz kontrolü.")):
                result = await speaker.speak(
                    ConversationReply(
                        language=language,
                        text=text,
                        status="answered",
                        session_id="package-smoke",
                        source_sequence=0,
                        mode="replay",
                    ),
                    play_audio=False,
                )
                if result.played or result.audio_duration_s <= 0:
                    raise RuntimeError("packaged TTS worker returned an invalid smoke result")
                call = await automatic.speak(
                    Utterance(
                        intent_id=f"package-smoke-{language}",
                        text=text,
                        generator_metadata={"language": language},
                    ),
                    play_audio=False,
                )
                if call.status is not PlaybackStatus.COMPLETED or speaker.worker_pid != pid:
                    raise RuntimeError("packaged shared speech smoke failed")
            print("Packaged EN/TR replies and announcements used one worker without playback.")
        finally:
            await speaker.aclose()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, default=Path("build/package/dist/Pitward"))
    parser.add_argument("--config", type=Path, default=Path("config/default.toml"))
    parser.add_argument("--tts-worker", type=Path, help="TTS worker outside the package")
    parser.add_argument("--require-cuda", action="store_true", help="fail if TTS runs on CPU")
    parser.add_argument("--skip-stt", action="store_true")
    parser.add_argument("--skip-tts", action="store_true")
    args = parser.parse_args()
    if args.skip_stt and args.skip_tts:
        parser.error("at least one worker must be selected")
    asyncio.run(
        smoke(
            args.package.resolve(),
            args.config.resolve(),
            stt=not args.skip_stt,
            tts=not args.skip_tts,
            tts_worker=args.tts_worker.resolve() if args.tts_worker else None,
            require_cuda=args.require_cuda,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
