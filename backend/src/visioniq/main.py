"""FastAPI application factory.

Run with ``uvicorn --factory visioniq.main:create_app`` so no work happens at import time.
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from visioniq import __version__
from visioniq.api.v1.router import api_router
from visioniq.core.config import ProcessRole, Settings, get_settings
from visioniq.core.errors import register_exception_handlers
from visioniq.core.limits import ClientRateLimitMiddleware
from visioniq.core.logging import configure_logging, get_logger
from visioniq.core.request_context import REQUEST_ID_HEADER, RequestContextMiddleware
from visioniq.core.request_limits import BodySizeLimitMiddleware
from visioniq.core.resources import AppResources, create_redis
from visioniq.core.security.client_address import EdgeProxy, TrustedProxies
from visioniq.core.security.cookies import CookiePolicy
from visioniq.core.security.csrf import CSRF_HEADER, CsrfMiddleware
from visioniq.core.security.direct_upload import TICKET_HEADER as UPLOAD_TICKET_HEADER
from visioniq.core.security.direct_upload import DirectUploadMiddleware
from visioniq.core.security.edge import EdgeProxyMiddleware
from visioniq.core.security.keys import SecurityKeys
from visioniq.db.session import create_engine, create_session_factory
from visioniq.modules.analysis.queue import CeleryJobQueue
from visioniq.modules.identity.resources import create_auth_resources
from visioniq.modules.live.resources import create_live_resources
from visioniq.modules.media.resources import create_media_resources

logger = get_logger(__name__)


def _ensure_directory(path: Path) -> None:
    try:
        # Owner-only, like everything below it (ADR-0012, point 3); an existing root is unchanged.
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        # Not fatal: readiness reports storage as unavailable until it is fixed.
        logger.warning("media_root_unavailable", path=str(path), exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create resources in order, each registered for cleanup before the next step runs, so a
    startup that fails or is cancelled part-way releases everything already created (and the
    server never starts serving). Authentication becomes available only after the password
    hasher has started (see :func:`create_auth_resources`)."""
    settings: Settings = app.state.settings
    async with AsyncExitStack() as stack:
        engine = create_engine(settings)
        stack.push_async_callback(engine.dispose)
        redis = create_redis(settings)
        stack.push_async_callback(redis.aclose)
        _ensure_directory(settings.media_root)
        app.state.resources = AppResources(
            settings=settings,
            engine=engine,
            session_factory=create_session_factory(engine),
            redis=redis,
        )
        app.state.auth = await create_auth_resources(
            settings, redis=redis, security_keys=app.state.security_keys, stack=stack
        )
        app.state.live = create_live_resources(settings, stack)
        app.state.media = create_media_resources(settings, stack)
        # Producer only: sends job IDs by task name, never imports worker code (ADR-0013).
        queue = CeleryJobQueue(settings)
        stack.callback(queue.close)
        app.state.analysis_queue = queue
        logger.info("api_started", environment=settings.environment.value, version=__version__)
        yield
    logger.info("api_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    if settings.process_role is not ProcessRole.API:
        # Another process's settings class applies fewer production rules: never serve with it.
        raise TypeError(f"create_app needs the API's Settings, not {type(settings).__name__}")
    configure_logging(settings)

    docs_enabled = settings.api_docs_enabled
    app = FastAPI(
        title="VisionIQ API",
        version=__version__,
        summary="Real-time computer vision and visual intelligence platform.",
        docs_url="/api/docs" if docs_enabled else None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json" if docs_enabled else None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    security_keys = SecurityKeys.from_settings(settings)
    app.state.security_keys = security_keys
    if not settings.trusted_proxies and settings.edge_proxy_secret is None:
        # Development/test only (production requires trusted proxies): every request reaches the
        # API through the Next.js proxy, so there is no per-user address to limit by.
        logger.info("ip_rate_limiting_disabled", reason="no_trusted_proxy")

    register_exception_handlers(app)

    # Middleware added last runs first: RequestContext → CORS → CSRF → body limit → routes.
    # CORS answers preflights; CSRF then rejects state-changing requests that CORS alone would
    # let through; the 16 KiB auth body limit applies only to requests that passed both.
    app.add_middleware(BodySizeLimitMiddleware)
    for endpoint, limit in [("media/images", 21), ("media/videos", 65), ("live", 2)]:
        app.add_middleware(
            BodySizeLimitMiddleware, path_prefix="/api/v1/" + endpoint, max_bytes=limit * 1024**2
        )
    for endpoint in ("calibration", "jobs"):
        app.add_middleware(BodySizeLimitMiddleware, path_prefix="/api/v1/" + endpoint)
    # Analysis requests are small JSON documents: the same 16 KiB limit.
    app.add_middleware(BodySizeLimitMiddleware, path_prefix="/api/v1/analyses")
    app.add_middleware(
        CsrfMiddleware,
        csrf_key=security_keys.csrf,
        allowed_origins=settings.cors_origins,
        cookie_policy=CookiePolicy.from_settings(settings),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        # Content-Disposition carries an upload's file name (raw-body uploads, /api/v1/media).
        allow_headers=[
            "Content-Type",
            "Content-Disposition",
            REQUEST_ID_HEADER,
            CSRF_HEADER,
            UPLOAD_TICKET_HEADER,
        ],
        expose_headers=[REQUEST_ID_HEADER],
        max_age=600,
    )
    if settings.edge_proxy_secret is not None:
        # Outside CORS: a request that skipped the edge is refused before anything else runs.
        app.add_middleware(
            EdgeProxyMiddleware,
            edge=EdgeProxy(settings.edge_proxy_secret.get_secret_value()),
        )
    if settings.api_requests_per_minute is not None:
        # Before everything but the request context: a flood is refused at the door.
        app.add_middleware(
            ClientRateLimitMiddleware,
            per_minute=settings.api_requests_per_minute,
            trusted=TrustedProxies(settings.trusted_proxies),
            edge=EdgeProxy(settings.edge_proxy_secret.get_secret_value())
            if settings.edge_proxy_secret is not None
            else None,
        )
    if settings.direct_upload_enabled:
        # Outside the edge and CSRF checks, which it replaces for a redeemed upload ticket only.
        app.add_middleware(DirectUploadMiddleware, allowed_origins=settings.cors_origins)
    app.add_middleware(RequestContextMiddleware)

    app.include_router(api_router)
    return app
