"""Database engine and session factories."""

from sqlalchemy import Engine
from sqlalchemy import create_engine as sa_create_engine
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker

import visioniq.db.all_models  # noqa: F401 - register every FK target in all processes
from visioniq.core.config import Settings


def create_engine(settings: Settings, *, application_name: str = "visioniq-api") -> AsyncEngine:
    """Create the async engine. Connections are opened lazily, so startup succeeds even if the
    database is temporarily down (readiness then reports it)."""
    return create_async_engine(
        str(settings.database_url),
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_pre_ping=True,
        echo=settings.database_echo,
        # Bound parameters (password hashes, emails, token hashes) never appear in exception
        # messages or logs. Only an explicit SQL echo (development only) shows them.
        hide_parameters=not settings.database_echo,
        connect_args={
            "application_name": application_name,
            "connect_timeout": settings.database_connect_timeout_s,
        },
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


def create_sync_engine(settings: Settings, *, application_name: str) -> Engine:
    """Synchronous engine for the email notifier (a plain blocking process, not asyncio), with
    the same safety settings as the API's engine. A small pool: the notifier is sequential."""
    return sa_create_engine(
        str(settings.database_url),
        pool_size=2,
        max_overflow=0,
        pool_pre_ping=True,
        echo=settings.database_echo,
        hide_parameters=not settings.database_echo,
        connect_args={
            "application_name": application_name,
            "connect_timeout": settings.database_connect_timeout_s,
        },
    )


def create_sync_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False, autoflush=False)
