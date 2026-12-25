"""Every process sees the complete ORM metadata.

Found by the Docker end-to-end check (2026-12-05): the API process never imported the model
catalogue's models, so the first ``POST /analyses`` failed with ``NoReferencedTableError``
(``analysis_jobs.model_key`` -> ``ml_models``). The test suite imports every model module, which
hid it; so each entry point is imported here in a fresh interpreter, exactly as it starts.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import TEST_DATABASE_URL, TEST_REDIS_URL, assert_is_test_database

PROBE = """
import importlib, sys
importlib.import_module(sys.argv[1])
from sqlalchemy.orm import configure_mappers
from visioniq.db.base import Base
configure_mappers()
Base.metadata.sorted_tables  # resolves every foreign key; raises if a target table is unknown
print(" ".join(sorted(Base.metadata.tables)))
"""

ENTRY_POINTS = [
    "visioniq.main",  # the API
    # The Celery worker: `visioniq.worker.app` itself defines no tasks; the worker imports its
    # task modules (TASK_MODULES) when it starts, and they are what touch the database.
    "visioniq.worker.tasks",
    "visioniq.worker.dispatch",
    "visioniq.worker.maintenance",
    "visioniq.worker.outbox_dispatcher",
]


def _tables(module: str, workdir: Path) -> set[str]:
    """Imports only: nothing connects. The URLs are pinned to the test services anyway, and the
    empty working directory has no .env to pick up."""
    assert_is_test_database(TEST_DATABASE_URL)
    environment = {
        **os.environ,
        "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
        "VISIONIQ_REDIS_URL": TEST_REDIS_URL,
    }
    result = subprocess.run(  # noqa: S603 - a fixed probe with this interpreter
        [sys.executable, "-c", PROBE, module],
        capture_output=True,
        text=True,
        cwd=workdir,
        env=environment,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return set(result.stdout.split())


@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("entry-points")


@pytest.fixture(scope="module")
def all_tables(workdir: Path) -> set[str]:
    tables = _tables("visioniq.db.all_models", workdir)
    assert {"ml_models", "analysis_jobs", "performance_measurements"} <= tables
    return tables


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_each_entry_point_loads_the_whole_schema(
    module: str, all_tables: set[str], workdir: Path
) -> None:
    assert _tables(module, workdir) == all_tables
