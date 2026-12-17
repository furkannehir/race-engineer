import hashlib
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest

from race_engineer import components
from race_engineer.build_identity import read_build_identity
from race_engineer.components import Artifact, artifact_installed, install, load_manifest
from race_engineer.config import load_config
from race_engineer.installation import Installation
from race_engineer.version import __version__
from scripts.build_speech_runtime import DOWNLOADS

ROOT = Path(__file__).parents[1]


def test_frozen_installation_keeps_program_and_user_data_separate(tmp_path: Path) -> None:
    install = tmp_path / "Program Files/Pitward"
    bundle = install / "_internal"
    local = tmp_path / "LocalAppData"
    layout = Installation.discover(
        environ={"LOCALAPPDATA": str(local)},
        executable=install / "Pitward.exe",
        bundle_root=bundle,
        frozen=True,
    )
    config = layout.apply_to(load_config(ROOT / "config/default.toml", environ={}))

    assert layout.config_path == bundle / "config/default.toml"
    assert layout.data_root == local / "Pitward"
    assert config.paths.database_path == local / "Pitward/race_engineer.sqlite3"
    assert config.conversation.runtime.mode == "cpu"
    assert config.conversation.runtime.accelerated_executable_path is None
    assert config.conversation.runtime.accelerated_backend is None
    assert config.conversation.runtime.device is None
    assert config.conversation.runtime.model_path == (
        local / "Pitward/components/conversation/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
    )
    assert config.stt.worker_path == install / "workers/PitwardSTTWorker/PitwardSTTWorker.exe"
    assert config.conversation.model == "mistralai/Ministral-3-3B-Instruct-2512"
    assert config.conversation.context_planner == "ministral-native-v1"
    assert config.conversation.runtime.cpu_executable_path == (
        local / "Pitward/components/conversation/llama-b12088-cpu/llama-server.exe"
    )
    assert config.tts.worker_path == (install / "workers/PitwardTTSWorker/PitwardTTSWorker.exe")
    missing = layout.missing_required_components(config)
    assert config.conversation.runtime.model_path in missing
    assert config.stt.model_path / "model.safetensors" in missing
    assert config.tts.model_path / "conds.pt" in missing


def test_source_installation_preserves_repository_layout(tmp_path: Path) -> None:
    layout = Installation.discover(environ={}, cwd=tmp_path, frozen=False)
    config = load_config(ROOT / "config/default.toml", environ={})
    assert layout.data_root == tmp_path / "data"
    assert layout.logs_root == tmp_path / "logs"
    assert layout.apply_to(config) is config
    assert layout.missing_required_components(config) == ()


def test_uninstaller_deletes_only_owned_models_and_app_not_profiles_or_logs():
    script = (ROOT / "packaging/Pitward.iss").read_text(encoding="utf-8")
    section = script.split("[UninstallDelete]", 1)[1]
    targets = re.findall(r'^Type: filesandordirs; Name: "([^"]+)"', section, re.MULTILINE)
    assert set(targets) == {
        r"{localappdata}\Pitward\components", r"{localappdata}\Pitward\updates", "{app}"
    }
    assert r"{localappdata}\Pitward" not in targets


def test_build_identity_requires_matching_version_and_valid_commit(tmp_path: Path) -> None:
    commit = "a" * 40
    (tmp_path / "build-info.json").write_text(
        json.dumps({"version": __version__, "commit": commit}), encoding="utf-8"
    )
    assert read_build_identity(tmp_path).commit == "a" * 12
    (tmp_path / "build-info.json").write_text(
        json.dumps({"version": "999.0.0", "commit": commit}), encoding="utf-8"
    )
    assert read_build_identity(tmp_path).commit == "development"


def test_component_manifest_is_unique_pinned_and_confined() -> None:
    component_set, artifacts = load_manifest()
    ids = [artifact.artifact_id for artifact in artifacts]
    assert component_set == "5" and len(ids) == len(set(ids))
    assert not any(name.startswith("piper-") for name in ids)
    assert sum(artifact.size for artifact in artifacts) > 4_000_000_000
    for artifact in artifacts:
        assert all(part.url.startswith("https://") for part in artifact.sources)
        assert re.fullmatch(r"[0-9a-f]{64}", artifact.sha256)
        assert artifact.size > 0 and not artifact.destination.is_absolute()
        assert ".." not in artifact.destination.parts


def test_download_dashboard_matches_the_prepared_release_components() -> None:
    dashboard = ROOT / "website/pitward-downloads/public/release.json"
    release = json.loads(dashboard.read_text(encoding="utf-8"))
    assert release["version"] == __version__
    assert release["repository"] == "furkannehir/race-engineer"
    # The site shows the download every machine gets; NVIDIA machines add the GPU parts.
    always = components.applicable(load_manifest()[1], nvidia=False)
    assert release["componentBytes"] == sum(a.size for a in always)


def test_release_license_copies_match_the_recorded_upstream_texts() -> None:
    directory = ROOT / "distribution/licenses"
    sources = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    assert {
        "LFM-Open-License-v1.0.txt", "Ministral-Apache-2.0.txt",
        "Qwen3-ASR-Apache-2.0.txt", "Chatterbox-MIT.txt",
    } <= {
        source["file"] for source in sources["sources"]
    }
    for source in sources["sources"]:
        body = (directory / source["file"]).read_bytes()
        assert hashlib.sha256(body).hexdigest() == source["sha256"]


def test_default_packaged_model_and_runtime_match_the_verified_installer_manifest(tmp_path):
    from scripts.setup_dialogue_comparison import MODELS
    from scripts.setup_lfm3_trial import CPU

    MODEL = MODELS["ministral"]

    _, artifacts = load_manifest()
    layout = Installation.discover(environ={"PITWARD_DATA_DIR": str(tmp_path)}, frozen=True)
    config = layout.apply_to(load_config(ROOT / "config/default.toml", environ={}))
    runtime = config.conversation.runtime
    model = next(a for a in artifacts if a.artifact_id == "ministral-3-3b-instruct-2512-q4-k-m")
    cpu = next(a for a in artifacts if a.artifact_id == "llama-cpp-cpu-b12088")
    assert runtime.model_path == layout.components_root / model.destination
    assert runtime.cpu_executable_path == layout.components_root / cpu.destination / cpu.required
    assert (model.sha256, model.size) == (MODEL.sha256, MODEL.size)
    assert (cpu.sha256, cpu.size) == (CPU[0].sha256, CPU[0].size)
    assert model.license == "Apache-2.0"


def _zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, body in files.items():
            archive.writestr(name, body)
    return path


def _artifact(archive: Path, artifact_id: str, required: str, overlay_of: str | None = None):
    return Artifact(
        artifact_id=artifact_id,
        kind="zip",
        url=f"https://example.invalid/{archive.name}",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size=archive.stat().st_size,
        destination=Path("conversation/llama-cuda"),
        license="MIT",
        required=Path(required),
        overlay_of=overlay_of,
    )


def _serve(monkeypatch, archives: dict[str, Path]) -> None:
    def download(artifact: Artifact, target: Path) -> Path:
        copy = target.with_name(target.name + ".partial")
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archives[artifact.artifact_id], copy)
        return copy

    monkeypatch.setattr(components, "_download", download)


def _cuda_pair(tmp_path: Path, shared: bytes = b"same") -> tuple[Artifact, Artifact, dict]:
    base_zip = _zip(tmp_path / "llama.zip", {"llama-server.exe": b"exe", "LICENSE": b"same"})
    overlay_zip = _zip(tmp_path / "cudart.zip", {"cudart64_13.dll": b"dll", "LICENSE": shared})
    base = _artifact(base_zip, "llama-cuda", "llama-server.exe")
    overlay = _artifact(overlay_zip, "cudart", "cudart64_13.dll", overlay_of="llama-cuda")
    return base, overlay, {"llama-cuda": base_zip, "cudart": overlay_zip}


def test_overlay_extracts_into_the_base_folder_and_records_both_hashes(tmp_path, monkeypatch):
    base, overlay, archives = _cuda_pair(tmp_path)
    _serve(monkeypatch, archives)
    root = tmp_path / "components"
    install(root, (base, overlay))
    folder = root / "conversation/llama-cuda"
    assert (folder / "llama-server.exe").read_bytes() == b"exe"
    assert (folder / "cudart64_13.dll").read_bytes() == b"dll"
    marker = json.loads((folder / ".pitward-component.json").read_text(encoding="utf-8"))
    assert marker == {
        "id": "llama-cuda", "sha256": base.sha256, "overlays": {"cudart": overlay.sha256},
    }
    assert artifact_installed(root, base) and artifact_installed(root, overlay)
    assert not list(folder.rglob("*.partial"))


def test_overlay_never_replaces_a_different_existing_file(tmp_path, monkeypatch):
    base, overlay, archives = _cuda_pair(tmp_path, shared=b"different")
    _serve(monkeypatch, archives)
    root = tmp_path / "components"
    with pytest.raises(RuntimeError, match="overlay_conflict:cudart"):
        install(root, (base, overlay))
    assert (root / "conversation/llama-cuda/LICENSE").read_bytes() == b"same"
    assert artifact_installed(root, base) and not artifact_installed(root, overlay)


def test_reinstalled_base_drops_the_overlay_record(tmp_path, monkeypatch):
    base, overlay, archives = _cuda_pair(tmp_path)
    _serve(monkeypatch, archives)
    root = tmp_path / "components"
    install(root, (base, overlay))
    marker = root / "conversation/llama-cuda/.pitward-component.json"
    marker.write_text(json.dumps({"id": "llama-cuda", "sha256": "0" * 64}), encoding="utf-8")
    assert not artifact_installed(root, base) and not artifact_installed(root, overlay)
    install(root, (base, overlay))
    assert artifact_installed(root, base) and artifact_installed(root, overlay)


def test_overlay_without_its_base_folder_fails_closed(tmp_path, monkeypatch):
    _, overlay, archives = _cuda_pair(tmp_path)
    _serve(monkeypatch, archives)
    with pytest.raises(RuntimeError, match="overlay_base_missing:cudart"):
        install(tmp_path / "components", (overlay,))


@pytest.mark.parametrize("name", ["../escape.dll", ".pitward-component.json"])
def test_overlay_rejects_escaping_paths_and_marker_overwrites(tmp_path, monkeypatch, name):
    base, _, archives = _cuda_pair(tmp_path)
    bad_zip = _zip(tmp_path / "bad.zip", {"cudart64_13.dll": b"dll", name: b"x"})
    bad = _artifact(bad_zip, "cudart", "cudart64_13.dll", overlay_of="llama-cuda")
    _serve(monkeypatch, {**archives, "cudart": bad_zip})
    with pytest.raises(RuntimeError, match="unsafe_archive_path:cudart"):
        install(tmp_path / "components", (base, bad))
    assert not (tmp_path / "components/conversation/escape.dll").exists()


def test_manifest_rejects_an_overlay_without_an_earlier_matching_base(tmp_path):
    base, overlay, _ = _cuda_pair(tmp_path)
    moved = Artifact(**{**overlay.__dict__, "destination": Path("elsewhere")})
    for artifacts in ((overlay, base), (base, moved)):
        with pytest.raises(ValueError, match="invalid_overlay:cudart"):
            components._check_overlays(artifacts)
    components._check_overlays((base, overlay))


class _Response(io.BytesIO):
    status = 200


class _Server:
    """Serves byte bodies by URL, honoring Range unless told not to."""

    def __init__(self, bodies: dict[str, bytes], *, ranges: bool = True) -> None:
        self.bodies = bodies
        self.ranges = ranges
        self.requests: list[tuple[str, str | None]] = []

    def __call__(self, request, timeout):
        wanted = request.get_header("Range")
        self.requests.append((request.full_url, wanted))
        body = self.bodies[request.full_url]
        partial = bool(wanted) and self.ranges
        if partial:
            body = body[int(wanted.removeprefix("bytes=").removesuffix("-")):]
        response = _Response(body)
        response.status = 206 if partial else 200
        return response


def _split(monkeypatch, *, ranges: bool = True) -> tuple[Artifact, bytes, _Server]:
    bodies = {"https://host.invalid/v.001": b"abcdef", "https://host.invalid/v.002": b"ghij"}
    whole = b"".join(bodies.values())
    artifact = Artifact(
        artifact_id="voice", kind="file", url="", sha256=hashlib.sha256(whole).hexdigest(),
        size=len(whole), destination=Path("voice.bin"), license="MIT",
        parts=tuple(components.Part(url, len(body)) for url, body in bodies.items()),
    )
    server = _Server(bodies, ranges=ranges)
    monkeypatch.setattr(components.urllib.request, "urlopen", server)
    return artifact, whole, server


def test_split_download_joins_its_parts_and_checks_the_whole(tmp_path, monkeypatch):
    artifact, whole, server = _split(monkeypatch)
    install(tmp_path, (artifact,))
    assert (tmp_path / "voice.bin").read_bytes() == whole
    assert [wanted for _, wanted in server.requests] == [None, None]
    assert artifact_installed(tmp_path, artifact, hash_content=True)


@pytest.mark.parametrize(
    ("have", "expected"),
    [
        (4, [("v.001", "bytes=4-"), ("v.002", None)]),
        (6, [("v.002", None)]),
        (8, [("v.002", "bytes=2-")]),
    ],
)
def test_split_download_resumes_inside_the_interrupted_part(
    tmp_path, monkeypatch, have, expected
):
    artifact, whole, server = _split(monkeypatch)
    partial = tmp_path / ".downloads/voice.partial"
    partial.parent.mkdir()
    partial.write_bytes(whole[:have])
    install(tmp_path, (artifact,))
    assert (tmp_path / "voice.bin").read_bytes() == whole
    assert [(url.rsplit("/", 1)[-1], wanted) for url, wanted in server.requests] == expected


def test_split_download_restarts_only_the_current_part_without_range_support(
    tmp_path, monkeypatch
):
    artifact, whole, server = _split(monkeypatch, ranges=False)
    partial = tmp_path / ".downloads/voice.partial"
    partial.parent.mkdir()
    partial.write_bytes(whole[:8])
    install(tmp_path, (artifact,))
    assert (tmp_path / "voice.bin").read_bytes() == whole
    assert {url for url, _ in server.requests} == {"https://host.invalid/v.002"}


def test_short_part_stops_the_download_and_resumes_next_time(tmp_path, monkeypatch):
    artifact, whole, server = _split(monkeypatch)
    server.bodies["https://host.invalid/v.001"] = b"abc"
    with pytest.raises(RuntimeError, match="download_incomplete:voice"):
        install(tmp_path, (artifact,))
    assert len(server.requests) == 1
    server.bodies["https://host.invalid/v.001"] = b"abcdef"
    install(tmp_path, (artifact,))
    assert (tmp_path / "voice.bin").read_bytes() == whole


def test_oversized_or_wrong_part_is_never_installed(tmp_path, monkeypatch):
    artifact, _, server = _split(monkeypatch)
    server.bodies["https://host.invalid/v.001"] = b"abcdefX"
    with pytest.raises(RuntimeError, match="download_too_large:voice"):
        install(tmp_path, (artifact,))
    server.bodies["https://host.invalid/v.001"] = b"ABCDEF"
    with pytest.raises(RuntimeError, match="checksum_failed:voice"):
        install(tmp_path, (artifact,))
    assert not (tmp_path / "voice.bin").exists()


def test_manifest_rejects_parts_that_do_not_add_up(monkeypatch):
    artifact, _, _ = _split(monkeypatch)
    components._check_parts(artifact)
    first, second = artifact.parts
    for change in (
        {"parts": (first,)},
        {"url": "https://host.invalid/v"},
        {"parts": ()},
        {"parts": (first, second, components.Part("https://host.invalid/v.003", 0))},
    ):
        with pytest.raises(ValueError, match="invalid_parts:voice"):
            components._check_parts(Artifact(**{**artifact.__dict__, **change}))


def test_nvidia_detection_looks_for_the_driver_cuda_library(tmp_path):
    assert not components.nvidia_driver_present({"SystemRoot": str(tmp_path)})
    (tmp_path / "System32").mkdir()
    (tmp_path / "System32/nvcuda.dll").write_bytes(b"")
    assert components.nvidia_driver_present({"SystemRoot": str(tmp_path)})


def test_gpu_components_are_selected_only_with_an_nvidia_driver(tmp_path):
    base, overlay, _ = _cuda_pair(tmp_path)
    gpu = tuple(
        Artifact(**{**artifact.__dict__, "optional": "nvidia"}) for artifact in (base, overlay)
    )
    model = Artifact(**{**base.__dict__, "artifact_id": "model", "destination": Path("m")})
    everything = (model, *gpu)
    assert components.applicable(everything, nvidia=False) == (model,)
    assert components.applicable(everything, nvidia=True) == everything


def test_overlay_must_share_its_base_download_condition(tmp_path):
    base, overlay, _ = _cuda_pair(tmp_path)
    gpu_only = Artifact(**{**overlay.__dict__, "optional": "nvidia"})
    with pytest.raises(ValueError, match="invalid_overlay:cudart"):
        components._check_overlays((base, gpu_only))


def test_installer_skips_gpu_components_without_an_nvidia_driver(tmp_path, monkeypatch, capsys):
    base, overlay, archives = _cuda_pair(tmp_path)
    gpu = tuple(
        Artifact(**{**artifact.__dict__, "optional": "nvidia"}) for artifact in (base, overlay)
    )
    _serve(monkeypatch, archives)
    monkeypatch.setattr(components, "load_manifest", lambda: ("5", gpu))
    monkeypatch.setattr(components, "nvidia_driver_present", lambda: False)
    root = tmp_path / "components"
    monkeypatch.setattr(
        "sys.argv", ["PitwardComponents", "install", "--accept-third-party-licenses",
                     "--root", str(root)],
    )
    assert components.main() == 0
    assert not (root / "conversation").exists()
    assert "skipping 0 MB of GPU components" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["PitwardComponents", "status", "--root", str(root)])
    assert components.main() == 0


def test_manifest_ships_the_cuda_12_4_runtime_for_nvidia_machines_only() -> None:
    _, artifacts = load_manifest()
    gpu = [a for a in artifacts if a.optional == "nvidia"]
    assert [a.artifact_id for a in gpu] == [
        "llama-cpp-cuda-12.4-b12088", "cudart-cuda-12.4-b12088",
        "speech-runtime-cuda-1",
    ]
    runtime, cudart, speech = gpu
    assert runtime.destination == cudart.destination == Path("conversation/llama-b12088-cuda-12.4")
    assert runtime.required == Path("llama-server.exe")
    assert cudart.required == Path("cudart64_12.dll")
    assert cudart.overlay_of == runtime.artifact_id and runtime.overlay_of is None
    assert all(
        "/releases/download/b12088/" in a.url and "cuda-12.4-x64" in a.url
        for a in (runtime, cudart)
    )
    assert cudart.license == "NVIDIA CUDA Toolkit EULA"
    assert speech.destination == Path("workers/PitwardTTSWorker-cuda")
    assert [part.url for part in speech.parts] == [
        f"{DOWNLOADS}/PitwardTTSWorker-cuda.zip.001", f"{DOWNLOADS}/PitwardTTSWorker-cuda.zip.002"
    ]
    assert "GPL-3.0" in speech.license and "NVIDIA cuDNN" in speech.license


def test_release_is_blocked_until_every_distribution_review_is_recorded(tmp_path, capsys):
    from scripts import check_release_clearance

    record = tmp_path / "clearance.json"
    cleared = {name: True for name in check_release_clearance.REQUIRED}
    record.write_text(json.dumps(cleared), encoding="utf-8")
    assert check_release_clearance.main(record) == 0
    record.write_text(json.dumps({**cleared, "cuda_runtime_terms_reviewed": False}), "utf-8")
    assert check_release_clearance.main(record) == 1
    assert "cuda_runtime_terms_reviewed" in capsys.readouterr().out


def _fake_installed(root: Path, artifact: Artifact) -> None:
    """Leave the files and marker that artifact_installed accepts, without downloading."""
    folder = root / artifact.destination
    folder.mkdir(parents=True, exist_ok=True)
    assert artifact.required is not None
    (folder / artifact.required).write_bytes(b"")
    marker = folder / ".pitward-component.json"
    record = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    if artifact.overlay_of is None:
        record.update(id=artifact.artifact_id, sha256=artifact.sha256)
    else:
        record.setdefault("overlays", {})[artifact.artifact_id] = artifact.sha256
    marker.write_text(json.dumps(record), encoding="utf-8")


def _frozen(tmp_path: Path) -> Installation:
    return Installation.discover(
        environ={"PITWARD_DATA_DIR": str(tmp_path / "data")},
        executable=tmp_path / "app/Pitward.exe",
        bundle_root=tmp_path / "app/_internal",
        frozen=True,
    )


def _nvidia(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "Windows/System32").mkdir(parents=True)
    (tmp_path / "Windows/System32/nvcuda.dll").write_bytes(b"")
    return {"SystemRoot": str(tmp_path / "Windows")}


def test_installed_build_uses_the_cuda_runtime_once_installed_and_keeps_cpu_fallback(tmp_path):
    layout = _frozen(tmp_path)
    gpu = [a for a in load_manifest()[1] if a.optional == "nvidia"]
    for artifact in gpu:
        _fake_installed(layout.components_root, artifact)
    config = layout.apply_to(load_config(ROOT / "config/default.toml", environ={}))
    runtime = config.conversation.runtime
    assert runtime.mode == "gpu"
    assert runtime.accelerated_executable_path == (
        layout.components_root / "conversation/llama-b12088-cuda-12.4/llama-server.exe"
    )
    assert (runtime.accelerated_backend, runtime.device) == ("cuda", "CUDA0")
    assert runtime.fallback_to_cpu is True
    assert runtime.cpu_executable_path.parent.name == "llama-b12088-cpu"


def _speech_runtime() -> Artifact:
    return Artifact(
        artifact_id="tts-worker-cuda", kind="zip", url="https://host.invalid/worker.zip",
        sha256="a" * 64, size=1, destination=Path("workers/PitwardTTSWorker-cuda"),
        license="MIT", required=Path("PitwardTTSWorker.exe"), optional="nvidia",
    )


def test_installed_build_speaks_with_the_cuda_worker_once_it_is_installed(tmp_path):
    layout = _frozen(tmp_path)
    packaged = tmp_path / "app/workers/PitwardTTSWorker/PitwardTTSWorker.exe"
    worker = next(a for a in load_manifest()[1] if a.destination.parts[0] == "workers")
    config = load_config(ROOT / "config/default.toml", environ={})
    on_cpu = layout.apply_to(config).tts
    assert (on_cpu.worker_path, on_cpu.device) == (packaged, "cpu")

    _fake_installed(layout.components_root, worker)
    applied = layout.apply_to(config)
    expected = layout.components_root / "workers/PitwardTTSWorker-cuda/PitwardTTSWorker.exe"
    assert (applied.tts.worker_path, applied.tts.device) == (expected, "auto")
    # The dialogue runtime is chosen on its own: a speech worker alone keeps it on CPU.
    assert applied.conversation.runtime.mode == "cpu"
    assert expected not in layout.missing_required_components(applied)


def test_stale_cuda_worker_is_not_used_after_an_update_pins_a_new_one(tmp_path, monkeypatch):
    layout = _frozen(tmp_path)
    worker = _speech_runtime()
    _fake_installed(layout.components_root, worker)
    newer = Artifact(**{**worker.__dict__, "sha256": "b" * 64})
    monkeypatch.setattr(components, "load_manifest", lambda: ("6", (newer,)))
    config = layout.apply_to(load_config(ROOT / "config/default.toml", environ={}))
    assert config.tts.worker_path == tmp_path / "app/workers/PitwardTTSWorker/PitwardTTSWorker.exe"


def test_installed_build_stays_on_cpu_until_the_whole_cuda_runtime_is_present(tmp_path):
    layout = _frozen(tmp_path)
    base = next(a for a in load_manifest()[1] if a.artifact_id == "llama-cpp-cuda-12.4-b12088")
    _fake_installed(layout.components_root, base)
    config = layout.apply_to(load_config(ROOT / "config/default.toml", environ={}))
    runtime = config.conversation.runtime
    assert runtime.mode == "cpu" and runtime.accelerated_executable_path is None
    assert not any("cuda" in str(path) for path in layout.missing_required_components(config))


def test_chosen_gpu_runtime_is_required_before_a_session_starts(tmp_path):
    layout = _frozen(tmp_path)
    for artifact in (a for a in load_manifest()[1] if a.optional == "nvidia"):
        _fake_installed(layout.components_root, artifact)
    config = layout.apply_to(load_config(ROOT / "config/default.toml", environ={}))
    executable = config.conversation.runtime.accelerated_executable_path
    assert executable is not None and executable not in layout.missing_required_components(config)
    executable.unlink()
    assert executable in layout.missing_required_components(config)


def test_missing_gpu_components_are_offered_only_on_nvidia_machines(tmp_path):
    layout = _frozen(tmp_path)
    nvidia = _nvidia(tmp_path)
    gpu = tuple(a for a in load_manifest()[1] if a.optional == "nvidia")
    assert layout.missing_gpu_components(nvidia) == gpu
    assert layout.missing_gpu_components({"SystemRoot": str(tmp_path / "none")}) == ()
    for artifact in gpu:
        _fake_installed(layout.components_root, artifact)
    assert layout.missing_gpu_components(nvidia) == ()
    source = Installation.discover(environ={}, cwd=tmp_path, frozen=False)
    assert source.missing_gpu_components(nvidia) == ()
