"""Fetch and verify model weights: ``python -m visioniq.ml.download``.

Weights are never bundled with VisionIQ and never downloaded by a job or at start-up. This command
uses the legacy registry: from the registry's pinned HTTPS URL, checked against its size and
SHA-256 before the file is moved into place (``visioniq.ml.weights``).

This historical utility is outside the active catalogue. No legacy download is approved.
Review docs/licensing.md and obtain permission before any download.
The command downloads nothing
unless ``--accept-terms`` is given, and prints each model's terms first.

    python -m visioniq.ml.download --list
    python -m visioniq.ml.download --accept-terms                    # every model
    python -m visioniq.ml.download --accept-terms detect-rfdetr-nano-coco
    python -m visioniq.ml.download --check                           # verify only, no network

Exit codes: 0 everything requested is present and verified; 1 a model is missing, fails its
checksum or could not be downloaded; 2 usage error.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from visioniq.ml.errors import ModelError
from visioniq.ml.registry import REGISTRY
from visioniq.ml.types import ModelSpec
from visioniq.ml.weights import fetch_weights, verified_weights

DEFAULT_DIR = "var/models"


def _say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _mb(size: int) -> str:
    return f"{size / 1_000_000:.0f} MB"


def _downloadable() -> dict[str, ModelSpec]:
    return {key: spec for key, spec in REGISTRY.items() if spec.weights is not None}


def _select(keys: Sequence[str]) -> list[ModelSpec] | None:
    models = _downloadable()
    unknown = [key for key in keys if key not in models]
    if unknown:
        sys.stderr.write(f"unknown model: {', '.join(unknown)} (see --list)\n")
        return None
    return [models[key] for key in keys] if keys else list(models.values())


def _terms(spec: ModelSpec) -> str:
    return f"{spec.license} — {spec.approved_use}"


def _list() -> int:
    for spec in _downloadable().values():
        size = _mb(spec.weights.size_bytes) if spec.weights is not None else "-"
        _say(f"{spec.key}  [{spec.task.value}]  {size}")
        _say(f"    {_terms(spec)}")
    return 0


def _check(specs: list[ModelSpec], directory: Path) -> int:
    failed = 0
    for spec in specs:
        try:
            verified_weights(spec, directory)
        except ModelError as error:
            failed += 1
            _say(f"{spec.key}: {error.reason}")
        else:
            _say(f"{spec.key}: verified")
    return 1 if failed else 0


def _fetch(specs: list[ModelSpec], directory: Path, timeout_s: float) -> int:
    total = sum(spec.weights.size_bytes for spec in specs if spec.weights is not None)
    _say(f"{len(specs)} model(s), up to {_mb(total)}, into {directory}")
    failed = 0
    for spec in specs:
        _say(f"{spec.key}: {_terms(spec)}")
        try:
            fetch_weights(spec, directory, timeout_s=timeout_s)
        except ModelError as error:
            failed += 1
            _say(f"{spec.key}: {error.reason}")
        except OSError as error:  # network or file system; the partial file is already gone
            failed += 1
            _say(f"{spec.key}: download_failed ({type(error).__name__})")
        else:
            _say(f"{spec.key}: verified")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m visioniq.ml.download",
        description="Download and verify VisionIQ model weights (development/evaluation only).",
    )
    parser.add_argument("models", nargs="*", help="model keys (default: every model)")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("VISIONIQ_MODELS_DIR") or DEFAULT_DIR),
        help="where verified weights live (default: $VISIONIQ_MODELS_DIR or var/models)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list the models and their terms")
    mode.add_argument("--check", action="store_true", help="verify cached weights; no network")
    parser.add_argument(
        "--accept-terms",
        action="store_true",
        help="confirm that the weights' terms (printed per model) allow your use",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="per-request timeout (s)")
    args = parser.parse_args(argv)

    if args.list:
        return _list()
    specs = _select(args.models)
    if specs is None:
        return 2
    if args.check:
        return _check(specs, args.models_dir)
    if not args.accept_terms:
        sys.stderr.write(
            "Nothing downloaded. Model weights carry their own terms (see --list and "
            "docs/model-catalog.md); re-run with --accept-terms to download them.\n"
        )
        return 2
    return _fetch(specs, args.models_dir, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
