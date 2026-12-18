import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from race_engineer import components
from scripts import build_speech_runtime as build

ROOT = Path(__file__).parents[1]


def _bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "PitwardTTSWorker"
    lib = bundle / "_internal/torch/lib"
    lib.mkdir(parents=True)
    (bundle / "PitwardTTSWorker.exe").write_bytes(b"worker")
    (lib / "torch_cuda.dll").write_bytes(bytes(range(256)) * 64)
    return bundle


def test_bundle_check_rejects_cpu_and_untrimmed_builds(tmp_path):
    bundle = _bundle(tmp_path)
    build.check_bundle(bundle)
    (bundle / "_internal/torch/lib" / build.TRIMMED[0]).write_bytes(b"")
    with pytest.raises(SystemExit, match=r"untrimmed CUDA libraries: cudnn_adv64_9\.dll"):
        build.check_bundle(bundle)
    (bundle / "_internal/torch/lib/torch_cuda.dll").unlink()
    with pytest.raises(SystemExit, match="not a CUDA build"):
        build.check_bundle(bundle)


def test_spec_trims_exactly_the_libraries_the_build_checks():
    spec = (ROOT / "packaging/PitwardTTSWorker.spec").read_text(encoding="utf-8")
    listed = spec.split("UNUSED_CUDA = {", 1)[1].split("}", 1)[0]
    assert set(re.findall(r'"([^"]+)"', listed)) == {name.lower() for name in build.TRIMMED}


def test_spec_leaves_out_the_gpl_japanese_package():
    spec = (ROOT / "packaging/PitwardTTSWorker.spec").read_text(encoding="utf-8")
    hidden = spec.split("hiddenimports=", 1)[1].split("],", 1)[0]
    excluded = spec.split("excludes=[", 1)[1].split("]", 1)[0]
    assert '"pykakasi"' not in hidden
    assert '"pykakasi"' in excluded


def test_spec_bundles_each_repaired_wheels_own_dll_folder():
    # onnx and soxr load msvcp140-<hash>.dll from their own .libs folder; PyInstaller alone
    # copies that name once, into pandas.libs, and the frozen worker can't import onnx.
    spec = (ROOT / "packaging/PitwardTTSWorker.spec").read_text(encoding="utf-8")
    assert 'SITE_PACKAGES.glob("*.libs/*.dll")' in spec
    assert "(str(dll), dll.parent.name)" in spec
    binaries = spec.split("binaries=", 1)[1].split("\n", 1)[0]
    assert "wheel_libs" in binaries


def test_bundle_carries_the_gpl_and_the_nvidia_permission(tmp_path):
    bundle = _bundle(tmp_path)
    build.add_pitward_license(bundle)
    assert (bundle / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    notices = (bundle / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "Additional permission under GNU GPL version 3 section 7" in notices


@pytest.mark.parametrize(("size", "expected"), [(10, [4, 4, 2]), (8, [4, 4])])
def test_split_parts_concatenate_to_the_archive(tmp_path, size, expected):
    body = bytes(range(size))
    archive = tmp_path / "worker.zip"
    archive.write_bytes(body)
    parts, sha256 = build.split(archive, part_size=4)
    assert parts == [(f"worker.zip.{i:03}", n) for i, n in enumerate(expected, 1)]
    assert b"".join((tmp_path / name).read_bytes() for name, _ in parts) == body
    assert sha256 == hashlib.sha256(body).hexdigest()
    assert len(list(tmp_path.iterdir())) == len(parts) + 1


def test_built_entry_loads_and_installs_from_its_parts(tmp_path, monkeypatch):
    archive = tmp_path / "PitwardTTSWorker-cuda.zip"
    build.pack(_bundle(tmp_path), archive)
    parts, sha256 = build.split(archive, part_size=archive.stat().st_size // 2 + 1)
    assert len(parts) == 2
    manifest = {
        "schema_version": "pitward-components.v1",
        "component_set": "6",
        "artifacts": [build.manifest_entry(parts, sha256)],
    }
    package = tmp_path / "package"
    (package / "assets").mkdir(parents=True)
    (package / "assets/components.v1.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(components, "files", lambda _: package)
    _, (artifact,) = components.load_manifest()
    assert all(part.url.startswith(f"{build.DOWNLOADS}/") for part in artifact.parts)

    def append(_artifact, part, temporary, _start, _offset):
        source_path = tmp_path / part.url.rsplit("/", 1)[-1]
        with temporary.open("ab") as output, source_path.open("rb") as source:
            shutil.copyfileobj(source, output)

    monkeypatch.setattr(components, "_download_part", append)
    root = tmp_path / "components"
    components.install(root, (artifact,))
    folder = root / "workers/PitwardTTSWorker-cuda"
    assert (folder / "PitwardTTSWorker.exe").read_bytes() == b"worker"
    assert (folder / "_internal/torch/lib/torch_cuda.dll").is_file()
    assert components.artifact_installed(root, artifact)
