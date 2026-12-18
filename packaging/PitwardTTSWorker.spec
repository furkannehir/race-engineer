# -*- mode: python ; coding: utf-8 -*-

import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

ROOT = Path.cwd().resolve()
SRC = ROOT / "src"

# Wheels repaired by delvewheel (onnx, soxr, pandas, ...) load renamed DLLs such as
# msvcp140-<hash>.dll from their own <package>.libs folder. PyInstaller copies a DLL name
# only once, into whichever folder it finds first, so put each folder back in full.
SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])
wheel_libs = [(str(dll), dll.parent.name) for dll in SITE_PACKAGES.glob("*.libs/*.dll")]

speech_data, speech_binaries, speech_hidden = collect_all("chatterbox")
speech_data += collect_data_files("transformers") + copy_metadata("chatterbox-tts")
speech_data += copy_metadata("transformers", recursive=True) + copy_metadata("torch")
speech_data += copy_metadata("diffusers", recursive=True)
perth_data, perth_binaries, perth_hidden = collect_all("perth")

analysis = Analysis(
    [str(ROOT / "packaging/tts_worker_entry.py")],
    pathex=[str(SRC)],
    binaries=speech_binaries + perth_binaries + wheel_libs,
    datas=speech_data + perth_data,
    hiddenimports=speech_hidden + perth_hidden + [
        "torch", "torchaudio", "sounddevice", "librosa", "scipy.signal", "safetensors.torch",
        "transformers", "chatterbox.mtl_tts", "s3tokenizer", "spacy_pkuseg",
    ],
    hookspath=[],
    runtime_hooks=[],
    # pykakasi is GPL-3.0 and only converts Japanese text, which Pitward never speaks. It
    # can't ship in one program with NVIDIA's libraries; Chatterbox skips it when missing.
    excludes=["PySide6", "qtawesome", "pygame", "pykakasi"],
    # Transformers 5 inspects source filenames while importing model classes.
    # PYZ code uses shortened filenames even when .py data is also included.
    module_collection_mode={"transformers": "py"},
    noarchive=False,
)
# Only in a CUDA build (scripts/build_speech_runtime.py), where they are 637 MB. Nothing
# links against them and Chatterbox never needs them: cuDNN's RNN/attention kernels, the
# multi-GPU solver, the alternate runtime compiler, and cuRAND.
UNUSED_CUDA = {
    "cudnn_adv64_9.dll",
    "cusolvermg64_11.dll",
    "nvrtc64_120_0.alt.dll",
    "curand64_10.dll",
}
analysis.binaries = [
    entry for entry in analysis.binaries if Path(entry[0]).name.lower() not in UNUSED_CUDA
]
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="PitwardTTSWorker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
bundle = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="PitwardTTSWorker",
)
