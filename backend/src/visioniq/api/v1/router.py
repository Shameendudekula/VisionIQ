from fastapi import APIRouter

from visioniq.modules.account.router import router as account
from visioniq.modules.analysis.jobs import router as jobs
from visioniq.modules.analysis.live import router as live_router
from visioniq.modules.analysis.profiles import router as profiles
from visioniq.modules.analysis.results import router as results
from visioniq.modules.analysis.router import router as analysis_router
from visioniq.modules.dashboard.router import router as dashboard
from visioniq.modules.health.router import router as health_router
from visioniq.modules.identity.recovery import router as recovery_router
from visioniq.modules.identity.router import router as identity_router
from visioniq.modules.live.router import router as socket_router
from visioniq.modules.media.container_routes import router as containers
from visioniq.modules.media.library import router as library
from visioniq.modules.media.router import router as media_router
from visioniq.modules.model_catalog.router import router as catalog
from visioniq.modules.performance.router import router as performance

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health_router)
api_router.include_router(socket_router)
api_router.include_router(identity_router)
api_router.include_router(recovery_router)
api_router.include_router(live_router)
api_router.include_router(containers)
api_router.include_router(library)
api_router.include_router(jobs)
api_router.include_router(profiles)
api_router.include_router(media_router)
api_router.include_router(analysis_router)

api_router.include_router(account)
api_router.include_router(dashboard)
api_router.include_router(performance)

api_router.include_router(results)

api_router.include_router(catalog)
