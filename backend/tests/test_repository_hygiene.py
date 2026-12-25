"""Secrets and backup archives can never be staged by accident (Step 0, 2026-11-23).

Two barriers, both pinned here:

- ``.gitignore`` keeps environment files, private keys, backups and archives out of
  ``git add .``;
- the pre-commit hook ``forbid-secrets-and-archives`` refuses them when someone uses
  ``git add -f``.

A backup archive of the project once sat inside the repository, unignored, with both
``backend/.env`` and ``frontend/.env.local`` in it.

These tests only read: ``git check-ignore --no-index`` matches paths against the ignore rules
without looking at the index, and ``git ls-files`` lists files. Neither changes anything.
For a source distribution there is no index. Validate the same paths with GitIgnoreSpec
and inspect every source filename, including files that would be ignored by Git.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]  # PyYAML ships no type information
from pathspec import GitIgnoreSpec

from tests.conftest import BACKEND_ROOT

REPO_ROOT = BACKEND_ROOT.parent
HOOK_ID = "forbid-secrets-and-archives"

MUST_BE_REFUSED = [
    ".env",
    "backend/.env",
    "frontend/.env.local",
    "frontend/.env.production",
    "backend/.env.test",
    "VisionIQ-backups/VisionIQ-2026-11-23_000000-B1-B6.tar.gz",
    "VisionIQ-backups/VisionIQ-2026-11-23_000000-B1-B6.manifest.txt",
    "VisionIQ-2026-11-23-B1-B6.tar.gz",
    "docs/old-docs.tgz",
    "backend/history.bundle",
    "frontend/export.zip",
    "snapshot.tar",
    "backend/tests/server.key",
    "certs/server.pem",
    "client.p12",
    "client.pfx",
]
MUST_BE_ALLOWED = [
    ".env.example",
    "backend/.env.example",
    "frontend/.env.example",
    "README.md",
    "docs/environment.md",
    "backend/src/visioniq/core/config.py",
]


GIT = shutil.which("git")
HAS_GIT = any((root / ".git").exists() for root in (REPO_ROOT, *REPO_ROOT.parents))
RULES = GitIgnoreSpec.from_lines((REPO_ROOT / ".gitignore").read_text().splitlines())


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    assert GIT is not None, "these checks need the git command"
    return subprocess.run(  # noqa: S603 - read-only git queries with fixed arguments
        [GIT, *args], cwd=REPO_ROOT, capture_output=True, check=False
    )


def is_ignored(path: str) -> bool:
    matched = RULES.match_file(path)
    if not HAS_GIT:
        return matched
    result = git("check-ignore", "--no-index", "--quiet", path)
    assert result.returncode in (0, 1), result.stderr.decode()
    assert matched == (result.returncode == 0)
    return result.returncode == 0


def hook() -> dict[str, Any]:
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    hooks = [h for repo in config["repos"] for h in repo["hooks"] if h["id"] == HOOK_ID]
    assert len(hooks) == 1, f"exactly one {HOOK_ID} hook expected"
    found: dict[str, Any] = hooks[0]
    return found


def hook_pattern() -> re.Pattern[str]:
    return re.compile(hook()["files"])


@pytest.mark.parametrize("path", MUST_BE_REFUSED)
def test_secrets_and_archives_are_ignored(path: str) -> None:
    assert is_ignored(path), f"{path} could be staged by `git add .`"


@pytest.mark.parametrize("path", MUST_BE_ALLOWED)
def test_examples_and_sources_are_not_ignored(path: str) -> None:
    assert not is_ignored(path), f"{path} is ignored, so it could never be committed"


def test_the_hook_fails_unconditionally() -> None:
    # pre-commit's `fail` language rejects every matching file; it needs no environment.
    assert hook()["language"] == "fail"


@pytest.mark.parametrize("path", MUST_BE_REFUSED)
def test_the_hook_refuses_secrets_and_archives(path: str) -> None:
    # pre-commit applies `files` with re.search to repository-relative paths.
    assert hook_pattern().search(path), f"the hook would let {path} be committed"


@pytest.mark.parametrize("path", MUST_BE_ALLOWED)
def test_the_hook_allows_examples_and_sources(path: str) -> None:
    assert not hook_pattern().search(path), f"the hook would refuse {path}"


# Tool-generated trees skipped by the distribution walk. Nothing else is skipped.
GENERATED_DIRS = {
    ".git",
    ".next",
    "node_modules",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "__pycache__",
    ".venv",
    ".qa",
}


def run_git(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    """Git in ``root`` without the user's global or system configuration."""
    assert GIT is not None, "these checks need the git command"
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(  # noqa: S603 - fixed git arguments in a test-owned directory
        [GIT, *args], cwd=root, capture_output=True, check=False, env=env
    )


def is_checkout(root: Path) -> bool:
    """True when ``root`` is the top of its own Git work tree, not a copy inside another one."""
    if GIT is None:
        return False
    result = run_git(root, "rev-parse", "--show-toplevel")
    return result.returncode == 0 and Path(result.stdout.decode().strip()).resolve() == (
        root.resolve()
    )


def checkout_files(root: Path) -> list[str]:
    """Tracked, staged and stageable files: everything ``git add -A`` could commit."""
    result = run_git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    assert result.returncode == 0, result.stderr.decode()
    return [p for p in result.stdout.decode().split("\0") if p]


def distribution_files(root: Path) -> list[str]:
    """Every file of a source distribution without Git (for example a ZIP), ignored or not."""
    paths = []
    for current, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in GENERATED_DIRS]
        paths.extend(os.path.relpath(os.path.join(current, n), root) for n in names)
    return paths


def refused(paths: list[str]) -> list[str]:
    return sorted(p for p in paths if hook_pattern().search(p))


def test_no_tracked_or_stageable_file_is_a_secret_or_archive() -> None:
    # In a Git checkout, git-ignored local configuration such as .env is legitimate; what must
    # never happen is a secret or archive that is tracked, staged or stageable. A source
    # distribution has no index, so there every file counts, even one matching .gitignore.
    paths = checkout_files(REPO_ROOT) if is_checkout(REPO_ROOT) else distribution_files(REPO_ROOT)
    assert "backend/src/visioniq/main.py" in paths
    assert ".env.example" in paths
    assert refused(paths) == []


@pytest.mark.parametrize("path", [".env", "backend/.env", "frontend/.env.local"])
def test_local_configuration_present_in_the_checkout_is_ignored(path: str) -> None:
    if not (REPO_ROOT / path).exists():
        pytest.skip(f"no local {path}")
    assert is_ignored(path)
    if is_checkout(REPO_ROOT):
        assert path not in checkout_files(REPO_ROOT)


# ── Regression coverage on throwaway repositories ──────────────────────────────


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A fresh Git work tree with this repository's .gitignore and one source file."""
    if GIT is None:
        pytest.skip("needs the git command")
    root = tmp_path / "checkout"
    (root / "backend").mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / ".gitignore", root / ".gitignore")
    (root / "README.md").write_text("synthetic\n")
    (root / ".env.example").write_text("APP_KEY=\n")
    assert run_git(root, "init", "-q").returncode == 0
    return root


def test_an_ignored_env_file_does_not_fail_a_checkout(sandbox: Path) -> None:
    (sandbox / ".env").write_text("APP_KEY=synthetic-secret\n")
    (sandbox / "backend" / ".env").write_text("APP_KEY=synthetic-secret\n")
    assert is_checkout(sandbox)
    files = checkout_files(sandbox)
    assert ".env.example" in files
    assert refused(files) == []
    # The same tree shipped without Git must still be refused.
    assert refused(distribution_files(sandbox)) == [".env", "backend/.env"]


@pytest.mark.parametrize("path", [".env", "frontend/.env.local", "certs/server.pem"])
def test_a_force_added_secret_is_reported(sandbox: Path, path: str) -> None:
    target = sandbox / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("synthetic-secret\n")
    assert refused(checkout_files(sandbox)) == []
    assert run_git(sandbox, "add", "-f", path).returncode == 0
    assert refused(checkout_files(sandbox)) == [path]


@pytest.mark.parametrize(
    "path", ["VisionIQ-backups/snapshot.tar.gz", "export.zip", "history.bundle", "snapshot.tgz"]
)
def test_a_prohibited_archive_is_reported_when_staged(sandbox: Path, path: str) -> None:
    target = sandbox / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"synthetic archive")
    assert refused(checkout_files(sandbox)) == []
    assert run_git(sandbox, "add", "-f", path).returncode == 0
    assert refused(checkout_files(sandbox)) == [path]


def test_a_copy_inside_another_repository_is_treated_as_a_distribution(sandbox: Path) -> None:
    nested = sandbox / "unpacked"
    nested.mkdir()
    (nested / ".env").write_text("APP_KEY=synthetic-secret\n")
    assert not is_checkout(nested)
    assert refused(distribution_files(nested)) == [".env"]
