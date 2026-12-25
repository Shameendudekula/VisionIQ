"""``python -m visioniq.ml.download``: nothing is fetched without ``--accept-terms``; whatever is
fetched is verified before it is kept. The network is replaced by an in-memory response."""

import hashlib
import io
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from visioniq.ml import download
from visioniq.ml.errors import WeightsChecksumError, WeightsMissingError
from visioniq.ml.registry import REGISTRY
from visioniq.ml.types import ModelSpec, WeightsSource

PAYLOAD = b"weights for the download command " * 64


class _Response(io.BytesIO):
    def __enter__(self) -> "_Response":
        return self


def _spec(key: str, payload: bytes) -> ModelSpec:
    base = REGISTRY["detect-rfdetr-nano-coco"]
    fields: dict[str, Any] = {f: getattr(base, f) for f in base.__dataclass_fields__}
    fields["key"] = key
    fields["weights"] = WeightsSource(
        url=f"https://example.test/{key}.pth",
        sha256=hashlib.sha256(payload).hexdigest(),
        filename=f"{key}.pth",
        size_bytes=len(payload),
    )
    return ModelSpec(**fields)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records every URL opened and serves ``PAYLOAD``."""
    opened: list[str] = []

    def urlopen(request: urllib.request.Request, **_: object) -> _Response:
        opened.append(request.full_url)
        return _Response(PAYLOAD)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return opened


@pytest.fixture
def small_registry(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModelSpec]:
    models = {key: _spec(key, PAYLOAD) for key in ("model-a", "model-b")}
    monkeypatch.setattr(download, "REGISTRY", models)
    return models


def test_the_list_names_every_model_with_its_size_and_terms(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert download.main(["--list"]) == 0
    out = capsys.readouterr().out
    for key, spec in REGISTRY.items():
        assert spec.weights is not None
        assert key in out
        assert spec.approved_use in out
    assert "MB" in out


def test_nothing_is_downloaded_without_accepting_the_terms(
    tmp_path: Path, no_network: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert download.main(["--models-dir", str(tmp_path / "models")]) == 2
    assert no_network == []
    assert not (tmp_path / "models").exists()
    assert "--accept-terms" in capsys.readouterr().err


def test_unknown_models_are_refused(tmp_path: Path, no_network: list[str]) -> None:
    argv = ["--accept-terms", "--models-dir", str(tmp_path), "no-such-model"]
    assert download.main(argv) == 2
    assert no_network == []


def test_accepted_downloads_are_verified_and_then_checked(
    tmp_path: Path,
    no_network: list[str],
    small_registry: dict[str, ModelSpec],
    capsys: pytest.CaptureFixture[str],
) -> None:
    models = tmp_path / "models"
    assert download.main(["--check", "--models-dir", str(models)]) == 1
    assert capsys.readouterr().out.count(WeightsMissingError.reason) == 2

    assert download.main(["--accept-terms", "--models-dir", str(models), "model-a"]) == 0
    assert no_network == ["https://example.test/model-a.pth"]
    assert (models / "model-a.pth").read_bytes() == PAYLOAD
    assert not (models / "model-b.pth").exists()

    # A second run downloads only what is missing.
    assert download.main(["--accept-terms", "--models-dir", str(models)]) == 0
    assert no_network == ["https://example.test/model-a.pth", "https://example.test/model-b.pth"]
    capsys.readouterr()
    assert download.main(["--check", "--models-dir", str(models)]) == 0
    assert capsys.readouterr().out.count(": verified") == 2

    # A changed file fails the check and is never reported as verified.
    (models / "model-b.pth").write_bytes(PAYLOAD[:-1] + b"!")
    assert download.main(["--check", "--models-dir", str(models)]) == 1
    assert f"model-b: {WeightsChecksumError.reason}" in capsys.readouterr().out


def test_a_tampered_or_failed_download_keeps_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_registry: dict[str, ModelSpec],
    capsys: pytest.CaptureFixture[str],
) -> None:
    def tampered(request: urllib.request.Request, **_: object) -> _Response:
        if request.full_url.endswith("model-a.pth"):
            return _Response(PAYLOAD + b"x")
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", tampered)
    models = tmp_path / "models"
    assert download.main(["--accept-terms", "--models-dir", str(models)]) == 1
    out = capsys.readouterr().out
    assert f"model-a: {WeightsChecksumError.reason}" in out
    assert "model-b: download_failed (URLError)" in out
    assert list(models.iterdir()) == []


def test_the_directory_defaults_to_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_registry: dict[str, ModelSpec]
) -> None:
    monkeypatch.setenv("VISIONIQ_MODELS_DIR", str(tmp_path))
    (tmp_path / "model-a.pth").write_bytes(PAYLOAD)
    (tmp_path / "model-b.pth").write_bytes(PAYLOAD)
    assert download.main(["--check"]) == 0
