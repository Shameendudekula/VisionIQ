"""Alembic environment.

The database URL comes from the migration settings (VISIONIQ_DATABASE_URL, which is required and
has no default; no other production setting is required to migrate), or from
``config.attributes["database_url"]`` when migrations are run programmatically (e.g. tests).
"""

from logging.config import fileConfig

from alembic import context
from alembic.util import CommandError
from sqlalchemy import Connection, create_engine, pool

import visioniq.db.all_models  # noqa: F401 - populates Base.metadata
from visioniq.core.config import ConfigurationError, get_migration_settings
from visioniq.db.base import Base

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    override = config.attributes.get("database_url")
    if isinstance(override, str):
        return override
    try:
        settings = get_migration_settings()
    except ConfigurationError as exc:
        # The alembic command line prints a CommandError as one "FAILED: ..." line, exit 1.
        raise CommandError(str(exc)) from None
    return str(settings.database_url)


def _configure(connection: Connection | None = None, url: str | None = None) -> None:
    context.configure(
        connection=connection,
        url=url,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        literal_binds=connection is None,
        dialect_opts={"paramstyle": "named"} if connection is None else {},
    )


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it (``alembic upgrade head --sql``)."""
    _configure(url=_database_url())
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
