"""Versioned, checksum-verified setup for Pitward's local AI components."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class Part:
    """One consecutive byte range of an artifact, hosted as its own file."""

    url: str
    size: int


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    kind: Literal["file", "zip"]
    url: str
    sha256: str
    size: int
    destination: Path
    license: str
    required: Path | None = None
    # A zip that extracts into another zip artifact's folder, such as cudart DLLs
    # beside llama-server.exe. Shared files must be identical.
    overlay_of: str | None = None
    # "nvidia": download only where an NVIDIA driver is installed.
    optional: Literal["nvidia"] | None = None
    # Replaces `url` for a file over the host's size limit. Concatenated in order, the
    # parts have this artifact's `size` and `sha256`.
    parts: tuple[Part, ...] = ()

    @property
    def sources(self) -> tuple[Part, ...]:
        return self.parts or (Part(self.url, self.size),)


def component_root(environ: dict[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    override = env.get("PITWARD_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve() / "components"
    local = env.get("LOCALAPPDATA")
    if not local:
        raise OSError("LOCALAPPDATA is unavailable; set PITWARD_DATA_DIR")
    return (Path(local) / "Pitward" / "components").resolve()


def load_manifest() -> tuple[str, tuple[Artifact, ...]]:
    resource = files("race_engineer").joinpath("assets/components.v1.json")
    raw: dict[str, Any] = json.loads(resource.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "pitward-components.v1":
        raise ValueError("unsupported component manifest")
    artifacts = tuple(
        Artifact(
            artifact_id=item["id"],
            kind=item["kind"],
            url=item.get("url", ""),
            sha256=item["sha256"],
            size=item["size"],
            destination=Path(item["destination"]),
            license=item["license"],
            required=Path(item["required"]) if item.get("required") else None,
            overlay_of=item.get("overlay_of"),
            optional=item.get("optional"),
            parts=tuple(Part(part["url"], part["size"]) for part in item.get("parts", ())),
        )
        for item in raw["artifacts"]
    )
    for artifact in artifacts:
        if artifact.optional not in (None, "nvidia"):
            raise ValueError(f"unknown_optional_condition:{artifact.artifact_id}")
        _check_parts(artifact)
    _check_overlays(artifacts)
    return str(raw["component_set"]), artifacts


def _check_parts(artifact: Artifact) -> None:
    if bool(artifact.url) == bool(artifact.parts) or (
        artifact.parts
        and (
            any(part.size <= 0 for part in artifact.parts)
            or sum(part.size for part in artifact.parts) != artifact.size
        )
    ):
        raise ValueError(f"invalid_parts:{artifact.artifact_id}")


def _check_overlays(artifacts: tuple[Artifact, ...]) -> None:
    seen: dict[str, Artifact] = {}
    for artifact in artifacts:
        if artifact.overlay_of is not None:
            base = seen.get(artifact.overlay_of)
            if (
                base is None
                or base.kind != "zip"
                or base.overlay_of is not None
                or artifact.kind != "zip"
                or artifact.required is None
                or artifact.destination != base.destination
                or artifact.optional != base.optional
            ):
                raise ValueError(f"invalid_overlay:{artifact.artifact_id}")
        seen[artifact.artifact_id] = artifact


def nvidia_driver_present(environ: dict[str, str] | None = None) -> bool:
    """Whether the NVIDIA driver's CUDA library is installed.

    A leftover DLL after a GPU swap passes this check; the CPU fallback covers that.
    """
    env = os.environ if environ is None else environ
    system_root = env.get("SystemRoot") or env.get("SYSTEMROOT") or r"C:\Windows"
    return (Path(system_root) / "System32" / "nvcuda.dll").is_file()


def applicable(artifacts: tuple[Artifact, ...], *, nvidia: bool) -> tuple[Artifact, ...]:
    """The artifacts this machine should have."""
    return tuple(a for a in artifacts if a.optional is None or (a.optional == "nvidia" and nvidia))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid_file(path: Path, artifact: Artifact, *, hash_content: bool) -> bool:
    if not path.is_file() or path.stat().st_size != artifact.size:
        return False
    return not hash_content or digest(path) == artifact.sha256


def _zip_installed(root: Path, artifact: Artifact) -> bool:
    if artifact.required is None:
        return False
    marker = root / artifact.destination / ".pitward-component.json"
    required = root / artifact.destination / artifact.required
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw, dict) or not required.is_file():
        return False
    if artifact.overlay_of is not None:
        overlays = raw.get("overlays")
        return isinstance(overlays, dict) and overlays.get(artifact.artifact_id) == artifact.sha256
    return raw.get("sha256") == artifact.sha256


def artifact_installed(
    root: Path, artifact: Artifact, *, hash_content: bool = False
) -> bool:
    if artifact.kind == "file":
        return _valid_file(root / artifact.destination, artifact, hash_content=hash_content)
    return _zip_installed(root, artifact)


def _request(url: str, offset: int) -> Any:
    headers = {"User-Agent": "Pitward component installer"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def _download_part(
    artifact: Artifact, part: Part, temporary: Path, part_start: int, offset: int
) -> None:
    """Append one part to the partial file, continuing `offset` bytes into that part."""
    response = _request(part.url, offset)
    if offset and getattr(response, "status", None) != 206:
        response.close()
        offset = 0
        response = _request(part.url, 0)
    remaining = part.size - offset
    last_report = 0.0
    with response, temporary.open("ab") as output:
        output.truncate(part_start + offset)
        while chunk := response.read(_CHUNK_SIZE):
            remaining -= len(chunk)
            if remaining < 0:
                raise RuntimeError(f"download_too_large:{artifact.artifact_id}")
            output.write(chunk)
            now = time.monotonic()
            if now - last_report >= 2:
                done = part_start + part.size - remaining
                print(f"  {artifact.artifact_id}: {done / artifact.size:.0%}", flush=True)
                last_report = now
    if remaining:
        # A later part must never be appended after a short one.
        raise RuntimeError(f"download_incomplete:{artifact.artifact_id}")


def _download(artifact: Artifact, target: Path) -> Path:
    temporary = target.with_name(target.name + ".partial")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    if temporary.exists() and temporary.stat().st_size >= artifact.size:
        if _valid_file(temporary, artifact, hash_content=True):
            return temporary
        temporary.unlink()
    part_start = 0
    for part in artifact.sources:
        part_end = part_start + part.size
        downloaded = temporary.stat().st_size if temporary.exists() else 0
        # Everything goes into one partial file, so its length says which part, and how
        # far into it, an interrupted download has to resume.
        if downloaded < part_end:
            _download_part(artifact, part, temporary, part_start, downloaded - part_start)
        part_start = part_end
    if not _valid_file(temporary, artifact, hash_content=True):
        raise RuntimeError(f"checksum_failed:{artifact.artifact_id}")
    return temporary


def _safe_extract(archive_path: Path, destination: Path, artifact: Artifact) -> None:
    staging = destination.with_name(destination.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    root = staging.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            target = (staging / item.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"unsafe_archive_path:{artifact.artifact_id}")
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    marker = staging / ".pitward-component.json"
    marker.write_text(
        json.dumps({"id": artifact.artifact_id, "sha256": artifact.sha256}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    if artifact.required is None or not (staging / artifact.required).is_file():
        raise RuntimeError(f"archive_missing_required_file:{artifact.artifact_id}")
    if destination.exists():
        shutil.rmtree(destination)
    staging.replace(destination)


def _write_marker(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _overlay_extract(archive_path: Path, destination: Path, artifact: Artifact) -> None:
    """Add an archive's files to an installed base folder without replacing any file."""
    marker = destination / ".pitward-component.json"
    try:
        record: dict[str, Any] = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"overlay_base_missing:{artifact.artifact_id}") from error
    if record.get("id") != artifact.overlay_of:
        raise RuntimeError(f"overlay_base_missing:{artifact.artifact_id}")
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            name = item.filename.replace("\\", "/")
            target = (root / name).resolve()
            if ":" in name or (root not in target.parents and target != root):
                raise RuntimeError(f"unsafe_archive_path:{artifact.artifact_id}")
            if stat.S_ISLNK(item.external_attr >> 16):
                raise RuntimeError(f"unsafe_archive_path:{artifact.artifact_id}")
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.name == marker.name:
                raise RuntimeError(f"unsafe_archive_path:{artifact.artifact_id}")
            if target.exists():
                incoming = hashlib.sha256()
                with archive.open(item) as stream:
                    while chunk := stream.read(_CHUNK_SIZE):
                        incoming.update(chunk)
                if not target.is_file() or digest(target) != incoming.hexdigest():
                    raise RuntimeError(f"overlay_conflict:{artifact.artifact_id}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Write beside the target, then rename, so an interrupted overlay never
            # leaves a truncated file that a retry would report as a conflict.
            partial = target.with_name(target.name + ".partial")
            with archive.open(item) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output)
            os.replace(partial, target)
    if artifact.required is None or not (destination / artifact.required).is_file():
        raise RuntimeError(f"archive_missing_required_file:{artifact.artifact_id}")
    overlays = record.get("overlays")
    record["overlays"] = {
        **(overlays if isinstance(overlays, dict) else {}),
        artifact.artifact_id: artifact.sha256,
    }
    _write_marker(marker, record)


def install(root: Path, artifacts: tuple[Artifact, ...]) -> None:
    downloads = root / ".downloads"
    for artifact in artifacts:
        if artifact_installed(root, artifact, hash_content=artifact.kind == "file"):
            print(f"Keeping {artifact.artifact_id}", flush=True)
            continue
        print(f"Downloading {artifact.artifact_id} ({artifact.license})", flush=True)
        filename = artifact.url.rsplit("/", 1)[-1] or artifact.artifact_id
        downloaded = _download(artifact, downloads / filename)
        destination = root / artifact.destination
        if artifact.overlay_of is not None:
            _overlay_extract(downloaded, destination, artifact)
            downloaded.unlink()
        elif artifact.kind == "zip":
            _safe_extract(downloaded, destination, artifact)
            downloaded.unlink()
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(downloaded, destination)
    print(f"Pitward components are ready in {root}")


def _status(root: Path, artifacts: tuple[Artifact, ...], *, verify: bool) -> bool:
    ready = True
    for artifact in artifacts:
        installed = artifact_installed(root, artifact, hash_content=verify)
        print(f"{'ready' if installed else 'missing'}  {artifact.artifact_id}")
        ready = ready and installed
    return ready


def main() -> int:
    parser = argparse.ArgumentParser(description="Install Pitward local AI components")
    parser.add_argument("command", choices=("status", "verify", "install"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--accept-third-party-licenses", action="store_true")
    args = parser.parse_args()
    component_set, artifacts = load_manifest()
    root = (args.root.resolve() if args.root else component_root())
    print(f"Pitward component set {component_set}")
    selected = applicable(artifacts, nvidia=nvidia_driver_present())
    skipped = sum(a.size for a in artifacts if a not in selected)
    if skipped:
        print(f"No NVIDIA driver found; skipping {skipped / 1_000_000:.0f} MB of GPU components")
    artifacts = selected
    if args.command == "install":
        if not args.accept_third_party_licenses:
            print(
                "Review the licenses shown in components.v1.json, then rerun with "
                "--accept-third-party-licenses."
            )
            return 2
        install(root, artifacts)
        return 0
    return 0 if _status(root, artifacts, verify=args.command == "verify") else 1


if __name__ == "__main__":
    raise SystemExit(main())
