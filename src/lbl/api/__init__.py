"""JSON API router tree (mounted at /api)."""

from fastapi import APIRouter

from .builds import router as builds_router
from .charts import router as charts_router
from .events import router as events_router
from .experiments import router as experiments_router
from .export import router as export_router
from .machines import router as machines_router
from .models import router as models_router
from .queue import router as queue_router
from .results import router as results_router
from .settings import router as settings_router
from .system import router as system_router
from .trials import router as trials_router

router = APIRouter()
router.include_router(system_router)
router.include_router(machines_router)
router.include_router(builds_router)
router.include_router(models_router)
router.include_router(experiments_router)
router.include_router(trials_router)
router.include_router(results_router)
router.include_router(export_router)
router.include_router(charts_router)
router.include_router(queue_router)
router.include_router(events_router)
router.include_router(settings_router)