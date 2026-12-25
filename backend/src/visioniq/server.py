"""The supported way to run the API: ``python -m visioniq.server [--host H] [--port P] [--reload]``.

Uvicorn's proxy-header handling is always disabled. Its default trusts ``X-Forwarded-For`` from
127.0.0.1 — exactly where the Next.js dev proxy runs, which forwards whatever the browser sent —
and it would overwrite the connection address the API needs to decide whether a request really
came through the trusted proxy. Client addresses are established by the API itself from
``VISIONIQ_TRUSTED_PROXIES`` (:mod:`visioniq.core.security.client_address`).
"""

import argparse
from collections.abc import Sequence
from typing import Any

import uvicorn

from visioniq.core.config import ConfigurationError, Environment, Settings, get_settings

APP = "visioniq.main:create_app"


def uvicorn_options(settings: Settings, *, host: str, port: int, reload: bool) -> dict[str, Any]:
    if reload and settings.environment is Environment.PRODUCTION:
        raise ValueError("--reload is not allowed in production")
    return {
        "factory": True,
        "host": host,
        "port": port,
        "reload": reload,
        "proxy_headers": False,
        "forwarded_allow_ips": None,
        "server_header": False,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m visioniq.server", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="development only")
    args = parser.parse_args(argv)
    try:
        settings = get_settings()
    except ConfigurationError as exc:
        # One clear line and exit status 1; the message holds no configured values.
        raise SystemExit(f"{parser.prog}: {exc}") from None
    options = uvicorn_options(settings, host=args.host, port=args.port, reload=args.reload)
    uvicorn.run(APP, **options)


if __name__ == "__main__":
    main()
