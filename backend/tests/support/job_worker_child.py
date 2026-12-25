"""Recovery harness for the original crash test, called only as a child."""

import sys
import threading
import uuid
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from tests.analysis_support import Script, World, make_runner
from tests.conftest import assert_is_test_database
from visioniq.storage.local import LocalStorage

if __name__ == "__main__":
    _, url, path, jid = sys.argv
    assert_is_test_database(url)
    engine = create_engine(url, hide_parameters=True)
    root = Path(path)
    world = World(
        engine,
        sessionmaker(engine, expire_on_commit=False),
        LocalStorage(root, min_free_bytes=0),
        root,
        uuid.uuid4(),
        uuid.uuid4(),
    )
    script = Script()
    script.block = threading.Event()
    script.hook = lambda: print("BLOCKED", flush=True)
    make_runner(world, script, heartbeat_interval_s=0.1).run(uuid.UUID(jid))
