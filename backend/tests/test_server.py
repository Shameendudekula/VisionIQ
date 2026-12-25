from pathlib import Path

import pytest
import uvicorn

from tests.conftest import make_production_settings, make_settings
from visioniq import server


@pytest.mark.parametrize("production", [False, True])
def test_uvicorn_proxy_handling_is_always_off(tmp_path: Path, production: bool) -> None:
    settings = make_production_settings(tmp_path) if production else make_settings(tmp_path)

    options = server.uvicorn_options(settings, host="0.0.0.0", port=8000, reload=False)  # noqa: S104

    assert options["proxy_headers"] is False
    assert options["forwarded_allow_ips"] is None
    assert options["server_header"] is False
    assert options["factory"] is True


def test_reload_is_refused_in_production(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--reload"):
        server.uvicorn_options(
            make_production_settings(tmp_path), host="127.0.0.1", port=8000, reload=True
        )
    assert server.uvicorn_options(make_settings(tmp_path), host="h", port=1, reload=True)["reload"]


def test_main_runs_the_app_factory_with_those_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(server, "get_settings", lambda: make_settings(tmp_path))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))

    server.main(["--host", "0.0.0.0", "--port", "9000"])  # noqa: S104

    assert calls == [
        (
            "visioniq.main:create_app",
            {
                "factory": True,
                "host": "0.0.0.0",  # noqa: S104
                "port": 9000,
                "reload": False,
                "proxy_headers": False,
                "forwarded_allow_ips": None,
                "server_header": False,
            },
        )
    ]
