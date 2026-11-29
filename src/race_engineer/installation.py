"""Source and frozen-installation paths for Pitward."""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from race_engineer import components
from race_engineer.config import AppConfig
from race_engineer.tts_metadata import MODEL_RELATIVE, model_files

_PRODUCT_DIRECTORY = "Pitward"


@dataclass(frozen=True)
class Installation:
    """All roots needed by the desktop application and packaged components."""

    frozen: bool
    install_root: Path
    bundle_root: Path
    data_root: Path

    @property
    def components_root(self) -> Path:
        return self.data_root / "components"

    @property
    def config_path(self) -> Path:
        return self.bundle_root / "config" / "default.toml"

    @property
    def settings_path(self) -> Path:
        return self.data_root / "control-panel.json"

    @property
    def logs_root(self) -> Path:
        return self.data_root / "logs" if self.frozen else self.install_root / "logs"

    @property
    def component_installer_path(self) -> Path:
        return self.install_root / "PitwardComponents.exe"

    @classmethod
    def discover(
        cls,
        *,
        environ: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        executable: Path | None = None,
        bundle_root: Path | None = None,
        frozen: bool | None = None,
    ) -> "Installation":
        env = os.environ if environ is None else environ
        is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
        working_root = (cwd or Path.cwd()).resolve()
        executable_path = (executable or Path(sys.executable)).resolve()
        install_root = executable_path.parent if is_frozen else working_root
        if bundle_root is None:
            detected = getattr(sys, "_MEIPASS", None) if is_frozen else None
            resources = Path(detected).resolve() if detected else install_root
        else:
            resources = bundle_root.resolve()
        override = env.get("PITWARD_DATA_DIR")
        if override:
            data_root = Path(override).expanduser().resolve()
        elif is_frozen:
            local = env.get("LOCALAPPDATA")
            if not local:
                raise OSError("LOCALAPPDATA is unavailable; set PITWARD_DATA_DIR")
            data_root = (Path(local) / _PRODUCT_DIRECTORY).resolve()
        else:
            data_root = working_root / "data"
        return cls(is_frozen, install_root, resources, data_root)

    def _cuda_artifacts(self, folder: str) -> tuple[components.Artifact, ...]:
        """The NVIDIA-only artifacts under one components folder."""
        _, artifacts = components.load_manifest()
        return tuple(
            a for a in artifacts
            if a.optional == "nvidia" and a.destination.parts[:1] == (folder,)
        )

    def _tts_worker(self) -> tuple[Path, bool]:
        """The downloaded CUDA speech worker when installed, else the packaged CPU one.

        The flag says whether the worker can use a GPU.
        """
        for artifact in self._cuda_artifacts("workers"):
            if artifact.required is not None and components.artifact_installed(
                self.components_root, artifact
            ):
                return self.components_root / artifact.destination / artifact.required, True
        return self.install_root / "workers/PitwardTTSWorker/PitwardTTSWorker.exe", False

    def pending_downloads(
        self, environ: dict[str, str] | None = None
    ) -> tuple[components.Artifact, ...]:
        """Manifest artifacts this machine should have but doesn't, in download order."""
        if not self.frozen:
            return ()
        _, artifacts = components.load_manifest()
        nvidia = components.nvidia_driver_present(environ)
        return tuple(
            a for a in components.applicable(artifacts, nvidia=nvidia)
            if not components.artifact_installed(self.components_root, a)
        )

    def missing_gpu_components(
        self, environ: dict[str, str] | None = None
    ) -> tuple[components.Artifact, ...]:
        """GPU components this NVIDIA machine could use but doesn't have yet.

        They never block a session: without them the engineer runs on CPU.
        """
        return tuple(a for a in self.pending_downloads(environ) if a.optional == "nvidia")

    def apply_to(self, config: AppConfig) -> AppConfig:
        """Resolve packaged runtime and writable paths without changing source-mode config."""
        if not self.frozen:
            return config
        root = self.components_root
        conversation = root / "conversation"
        stt = root / "stt"
        workers = self.install_root / "workers"
        tts_worker, cuda_speech = self._tts_worker()
        cuda = self._cuda_artifacts("conversation")
        if cuda and all(components.artifact_installed(root, a) for a in cuda):
            base = next(a for a in cuda if a.overlay_of is None)
            assert base.required is not None
            compute: dict[str, object] = {
                "mode": "gpu",
                "accelerated_executable_path": root / base.destination / base.required,
                "accelerated_backend": "cuda",
                "device": "CUDA0",
                # Unlike source mode, an installed build must keep working when the
                # GPU or driver can't run the CUDA build: fall back with a reason.
                "fallback_to_cpu": True,
            }
        else:
            compute = {
                "mode": "cpu",
                "accelerated_executable_path": None,
                "accelerated_backend": None,
                "device": None,
            }
        runtime = config.conversation.runtime.model_copy(
            update={
                **compute,
                "cpu_executable_path": conversation
                / config.conversation.runtime.cpu_executable_path.parent.name
                / config.conversation.runtime.cpu_executable_path.name,
                "model_path": conversation / config.conversation.runtime.model_path.name,
            }
        )
        return config.model_copy(
            update={
                "paths": config.paths.model_copy(
                    update={
                        "data_dir": self.data_root,
                        "database_path": self.data_root / "race_engineer.sqlite3",
                    }
                ),
                "conversation": config.conversation.model_copy(update={"runtime": runtime}),
                "stt": config.stt.model_copy(
                    update={
                        "worker_path": workers
                        / "PitwardSTTWorker"
                        / "PitwardSTTWorker.exe",
                        "model_path": stt / "Qwen3-ASR-0.6B-hf",
                    }
                ),
                "tts": config.tts.model_copy(
                    update={
                        "worker_path": tts_worker,
                        "device": config.tts.device if cuda_speech else "cpu",
                        "model_path": root / MODEL_RELATIVE,
                    }
                ),
            }
        )

    def missing_required_components(self, config: AppConfig) -> tuple[Path, ...]:
        """Return packaged runtime files that must exist before a live session can start."""
        if not self.frozen:
            return ()
        runtime = config.conversation.runtime
        accelerated = (
            (runtime.accelerated_executable_path,)
            if runtime.mode == "gpu" and runtime.accelerated_executable_path is not None
            else ()
        )
        candidates: tuple[Path, ...] = (
            runtime.cpu_executable_path,
            *accelerated,
            config.conversation.runtime.model_path,
            config.stt.worker_path
            or self.install_root / "workers/PitwardSTTWorker/PitwardSTTWorker.exe",
            config.stt.model_path / "config.json",
            config.stt.model_path / "model.safetensors",
            config.tts.worker_path
            or self.install_root / "workers/PitwardTTSWorker/PitwardTTSWorker.exe",
            *(config.tts.model_path / name for name in model_files(config.tts.model_variant)),
        )
        return tuple(path for path in candidates if not path.is_file())
