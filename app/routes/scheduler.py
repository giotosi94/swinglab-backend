"""
Scheduler / positions-tick routes (23/5 light APM).
"""
from fastapi import APIRouter
from datetime import datetime

from app.services.session_utils import get_market_session
from app.services.auto_trader import _get_orchestrator
from app.config import settings as app_settings
import os

router = APIRouter(prefix="/api/scheduler", tags=["scheduler"])


@router.get("/session")
async def scheduler_session():
    return get_market_session()


@router.get("/status")
async def scheduler_status():
    env_flag = os.getenv("INTERNAL_SCHEDULER", "").strip().lower()
    enabled = bool(getattr(app_settings, "INTERNAL_SCHEDULER", False)) or env_flag in ("1", "true", "yes", "on")
    return {
        "internal_scheduler": enabled,
        "positions_tick_minutes": int(getattr(app_settings, "POSITIONS_TICK_MINUTES", 15) or 15),
        "session": get_market_session(),
        "checked_at": datetime.utcnow().isoformat(),
    }


@router.post("/positions-tick")
async def positions_tick(force_apm: bool = True):
    """
    Tick leggero: APM urgent + APM analyze (nessuna full pipeline).
    Usabile da cron-job.org ogni 10–15 min OPPURE dallo scheduler interno.
    """
    orch = _get_orchestrator()
    result = await orch.run_positions_tick(force_apm=force_apm)
    return result
