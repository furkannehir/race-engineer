"""Build the CUDA speech worker and split it into release assets.

Run with `python -m scripts.build_speech_runtime`. Needs an NVIDIA GPU: the frozen worker
must speak on CUDA before it is packed. Nothing is uploaded. The output folder gets the
parts and the component manifest entry that pins them.
"""

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from scripts.smoke_packaged_workers import smoke

ROOT = Path(__file__).resolve().parents[1]
# GitHub allows 2 GiB per release asset.
PART_SIZE = 2_000_000_000
TAG = "speech-runtime-cuda-1"
DOWNLOADS = f"https://github.com/furkannehir/race-engineer/releases/download/{TAG}"
# Must match UNUSED_CUDA in packaging/PitwardTTSWorker.spec.
TRIMMED = (
    "cudnn_adv64_9.dll",
    "cusolverMg64_11.dll",
    "nvrtc64_120_0.alt.dll",
    "curand64_10.dll",
)
_CHUNK = 1024 * 1024


def check_bundle(bundle: Path) -> None:
    """Reject a CPU build, or a CUDA build the spec failed to trim."""
    lib = bundle / "_internal/torch/lib"
    if not (lib / "torch_cuda.dll").is_file():
        raise SystemExit("not a CUDA build: run setup_radio_tts.py --backend cuda first")
    kept = [name for name in TRIMMED if (lib / name).exists()]
    if kept:
        raise SystemExit(f"untrimmed CUDA libraries: {', '.join(kept)}")


def add_pitward_license(bundle: Path) -> None:
    """The worker downloads on its own, so it carries the GPL and the NVIDIA permission."""
    shutil.copy2(ROOT / "LICENSE", bundle)
    shutil.copy2(ROOT / "distribution/THIRD_PARTY_NOTICES.md", bundle)


def pack(bundle: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        for path in sorted(p for p in bundle.rglob("*") if p.is_file()):
            output.write(path, path.relative_to(bundle).as_posix())


def split(archive: Path, part_size: int = PART_SIZE) -> tuple[list[tuple[str, int]], str]:
    """Write consecutive parts beside the archive; return their sizes and the whole sha256."""
    whole = hashlib.sha256()
    parts: list[tuple[str, int]] = []
    remaining = archive.stat().st_size
    with archive.open("rb") as source:
        while remaining:
            size = min(part_size, remaining)
            name = f"{archive.name}.{len(parts) + 1:03}"
            with (archive.parent / name).open("wb") as output:
                left = size
                while left:
                    chunk = source.read(min(_CHUNK, left))
                    whole.update(chunk)
                    output.write(chunk)
                    left -= len(chunk)
            parts.append((name, size))
            remaining -= size
    return parts, whole.hexdigest()


def manifest_entry(parts: list[tuple[str, int]], sha256: str) -> dict[str, object]:
    return {
        "id": f"chatterbox-worker-{TAG}",
        "kind": "zip",
        "parts": [{"url": f"{DOWNLOADS}/{name}", "size": size} for name, size in parts],
        "sha256": sha256,
        "size": sum(size for _, size in parts),
        "destination": "workers/PitwardTTSWorker-cuda",
        "required": "PitwardTTSWorker.exe",
        "license": "GPL-3.0, MIT, PyTorch BSD-3-Clause, NVIDIA CUDA Toolkit EULA, NVIDIA cuDNN",
        "optional": "nvidia",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tts-python",
        type=Path,
        default=ROOT / "data/tts-chatterbox/runtime/Scripts/python.exe",
        help="Python of the setup_radio_tts.py --backend cuda runtime, with PyInstaller",
    )
    args = parser.parse_args()
    python = str(args.tts_python.resolve())
    output = ROOT / "build/speech-runtime"
    if output.exists():
        shutil.rmtree(output)
    subprocess.run(
        [
            python, "-m", "PyInstaller", "--noconfirm", "--clean",
            "--distpath", str(output / "dist"), "--workpath", str(output / "work"),
            "packaging/PitwardTTSWorker.spec",
        ],
        check=True,
        cwd=ROOT,
    )
    bundle = output / "dist/PitwardTTSWorker"
    check_bundle(bundle)
    subprocess.run(
        [
            python, "scripts/collect_distribution_licenses.py",
            "--output", str(bundle / "licenses"),
        ],
        check=True,
        cwd=ROOT,
    )
    add_pitward_license(bundle)
    asyncio.run(
        smoke(
            ROOT,
            ROOT / "config/default.toml",
            stt=False,
            tts=True,
            tts_worker=bundle / "PitwardTTSWorker.exe",
            require_cuda=True,
        )
    )
    print("Packing the worker; this takes several minutes.", flush=True)
    archive = output / "PitwardTTSWorker-cuda.zip"
    pack(bundle, archive)
    parts, sha256 = split(archive)
    archive.unlink()
    entry = output / "component.json"
    entry.write_text(json.dumps(manifest_entry(parts, sha256), indent=2) + "\n", encoding="utf-8")
    for name, size in parts:
        print(f"{name}: {size} bytes")
    print(f"Manifest entry: {entry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
