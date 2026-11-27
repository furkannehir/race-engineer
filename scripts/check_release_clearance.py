"""Fail public release publication while recorded distribution reviews are incomplete."""

import json
from pathlib import Path

REQUIRED = (
    "radio_cue_source_cleared",
    "speech_model_distribution_reviewed",
    # The CUDA runtime component installs NVIDIA's cudart and cuBLAS DLLs.
    "cuda_runtime_terms_reviewed",
)


def main(path: Path | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    path = path or root / "distribution/release-clearance.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in REQUIRED if raw.get(name) is not True]
    if missing:
        print("Public release blocked: " + ", ".join(missing))
        return 1
    print("Distribution clearance gates passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
