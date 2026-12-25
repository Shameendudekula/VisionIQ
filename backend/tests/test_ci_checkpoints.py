"""CI downloads exactly the catalogued checkpoints and verifies them before use or caching."""

from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML ships no type information

from tests.conftest import BACKEND_ROOT
from visioniq.ml.catalogue import FILES, SHA256

REPO_ROOT = BACKEND_ROOT.parent
SUMS = REPO_ROOT / ".github" / "checkpoints.sha256"


def backend_steps() -> list[dict[str, Any]]:
    workflow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())
    steps: list[dict[str, Any]] = workflow["jobs"]["backend"]["steps"]
    return steps


def test_the_ci_checksum_file_pins_exactly_the_catalogued_checkpoints() -> None:
    pinned = {}
    for line in SUMS.read_text().splitlines():
        digest, name = line.split("  ")
        pinned[name] = digest
    assert pinned == {name: SHA256[name] for name in FILES.values()}


def test_ci_verifies_checkpoints_before_tests_and_before_caching() -> None:
    steps = backend_steps()
    names = [step.get("name", step.get("run", step.get("uses", ""))) for step in steps]
    verify = names.index("Verify checkpoints")
    assert names.index("Download checkpoints") < verify < names.index("Save verified checkpoints")
    assert verify < next(i for i, n in enumerate(names) if "pytest" in n)
    assert "if" not in steps[verify], "verification must also run on a cache hit"
    assert "sha256sum --strict -c" in steps[verify]["run"]
    download = steps[names.index("Download checkpoints")]["run"]
    assert "https://download.pytorch.org/models/" in download
    assert "checkpoints.sha256" in download
    pytest_step = steps[next(i for i, n in enumerate(names) if "pytest" in n)]["run"]
    assert " -k " not in pytest_step and "--deselect" not in pytest_step
