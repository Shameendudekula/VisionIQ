"""Both Celery roles and direct Redis pools must verify the server identity."""

import ssl
from contextlib import AsyncExitStack
from pathlib import Path

import pytest
from pydantic import ValidationError
from redis import Redis

from tests.conftest import make_production_settings, make_settings
from visioniq.core.resources import create_redis
from visioniq.modules.analysis.queue import CeleryJobQueue
from visioniq.modules.live.resources import create_live_resources
from visioniq.worker.app import create_celery_app


@pytest.mark.parametrize("separate", [False, True])
async def test_verified_redis_connections(tmp_path: Path, separate: bool) -> None:
    settings = make_settings(
        tmp_path,
        redis_url="rediss://cache.invalid/0",
        broker_url="rediss://queue.invalid/1" if separate else None,
    )
    publisher = CeleryJobQueue(settings)
    with create_celery_app(settings) as worker:
        for app in [worker, publisher._app]:
            for connection in [app.connection_for_read(), app.connection_for_write()]:
                assert connection.hostname == ("queue.invalid" if separate else "cache.invalid")
                assert connection.ssl["ssl_cert_reqs"] == ssl.CERT_REQUIRED
                assert connection.ssl["ssl_check_hostname"] is True
    publisher.close()
    async with AsyncExitStack() as stack:
        api = create_redis(settings)
        stack.push_async_callback(api.aclose)
        live = create_live_resources(settings, stack).redis
        with Redis.from_url(str(settings.redis_url)) as sync:
            for client in (api, live, sync):
                opts = client.connection_pool.connection_kwargs
                assert opts["ssl_cert_reqs"] == "required"
                assert opts["ssl_check_hostname"] is True


@pytest.mark.parametrize("field", ["redis_url", "broker_url"])
@pytest.mark.parametrize(
    "query",
    [
        "ssl_cert_reqs=none",
        "ssl_cert_reqs=optional",
        "ssl_check_hostname=false",
        "ssl_check_hostname=0",
        "ssl_cert_reqs=none&ssl_cert_reqs=required",
        "ssl_ca_certs=/tmp/other",
        "ssl=false",
        "transport=redis",
    ],
)
def test_reject_tls_overrides(tmp_path: Path, field: str, query: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, **{field: "rediss://cache.invalid/0?" + query})


def test_cloud_refuses_plaintext(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="rediss"):
        make_production_settings(tmp_path, ml_on_demand=True, redis_url="redis://redis/0")
    with pytest.raises(ValidationError, match="rediss"):
        make_production_settings(tmp_path, broker_url="redis://queue.invalid/0")


def test_celery_environment_cannot_bypass_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CELERY_BROKER_WRITE_URL", "redis://queue.invalid/0")
    with pytest.raises(ValueError, match="VISIONIQ_BROKER_URL"):
        create_celery_app(make_settings(tmp_path))
