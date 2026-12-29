from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import asyncio
import os

from app.db.mongodb import connect_db, close_db
from app.routes import sectors, assets, scanner, targets, data
from app.routes import agents
from app.routes import settings
from app.routes import trades
from app.routes import ml
from app.routes import debug
from app.routes import telegram
from app.routes import system
from app.routes import crash_deploy
from app.routes import scheduler as scheduler_routes
from app.routes import metals as metals_routes
from app.routes import auth as auth_routes
from app.config import settings as app_settings

_scheduler_task = None


async def _positions_tick_loop():
    """Internal 23/5 loop: APM/positions only. Controlled by INTERNAL_SCHEDULER."""
    from app.services.auto_trader import _get_orchestrator
    from app.services.session_utils import get_market_session

    interval = max(5, int(getattr(app_settings, "POSITIONS_TICK_MINUTES", 15) or 15)) * 60
    print(f"[SCHEDULER] positions-tick loop started (every {interval // 60} min)")
    # small delay after boot
    await asyncio.sleep(20)
    while True:
        try:
            session = get_market_session()
            # Always record equity snapshot (even outside market hours)
            try:
                from app.services.alpaca_trader import get_account
                from app.db.mongodb import get_db
                account = await get_account()
                if account:
                    db = get_db()
                    await db.equity_snapshots.insert_one({
                        "ts": datetime.utcnow(),
                        "equity": float(account.get("equity", 0)),
                        "cash": float(account.get("cash", 0)),
                        "buying_power": float(account.get("buying_power", 0)),
                        "session": session.get("session"),
                    })
                    # Keep only last 7 days of snapshots
                    cutoff = datetime.utcnow() - timedelta(days=7)
                    await db.equity_snapshots.delete_many({"ts": {"$lt": cutoff}})
            except Exception as snap_err:
                print(f"[SCHEDULER] equity snapshot error: {snap_err}")

            # Sectors and macro once an hour. Replaces the external crons.
            try:
                last = getattr(app, "_sectors_refresh_at", None)
                due = not last or (datetime.utcnow() - last).total_seconds() > 3600
                if due:
                    from app.services.data_fetcher import fetch_and_analyze_sectors
                    await fetch_and_analyze_sectors()
                    from app.routes.data import refresh_market_data
                    await refresh_market_data()
                    app._sectors_refresh_at = datetime.utcnow()
                    print("[SCHEDULER] sectors and macro refreshed")
            except Exception as sec_err:
                print(f"[SCHEDULER] sectors refresh error: {sec_err}")

            # Telegram briefs, once each, weekdays. Times in UTC: 13:00 = 14:00 CET, 21:30 = 22:30 CET.
            try:
                now = datetime.utcnow()
                day = now.date().isoformat()
                if now.weekday() < 5 and now.hour == 13 and getattr(app, "_brief_day", None) != day:
                    from app.services.telegram_bot import send_daily_briefing
                    await send_daily_briefing()
                    app._brief_day = day
                    print("[SCHEDULER] morning brief sent")
                if now.weekday() < 5 and now.hour == 21 and now.minute >= 30 and getattr(app, "_report_day", None) != day:
                    from app.services.telegram_bot import send_evening_report
                    await send_evening_report()
                    app._report_day = day
                    print("[SCHEDULER] evening report sent")
            except Exception as brief_err:
                print(f"[SCHEDULER] brief error: {brief_err}")

            if session.get("is_open"):
                try:
                    from app.services.data_fetcher import refresh_index_bars
                    await refresh_index_bars()
                except Exception as idx_err:
                    print(f"[SCHEDULER] index refresh error: {idx_err}")
                orch = _get_orchestrator()
                result = await orch.run_positions_tick(force_apm=True)
                print(
                    f"[SCHEDULER] tick status={result.get('status')} "
                    f"session={session.get('session')} "
                    f"positions={result.get('positions')} "
                    f"errors={result.get('errors')}"
                )
                # Stock data refresh once per open day. Replaces the morning cron jobs.
                try:
                    today = datetime.utcnow().date().isoformat()
                    if getattr(app, "_stocks_refresh_day", None) != today:
                        from app.routes.data import _run_stocks_pipeline_locked
                        app._stocks_refresh_day = today
                        asyncio.create_task(_run_stocks_pipeline_locked("scheduler"))
                        print("[SCHEDULER] stocks refresh started")
                except Exception as stock_err:
                    print(f"[SCHEDULER] stocks refresh error: {stock_err}")

                # Full pipeline (Alpha + Executor) every tick when open
                try:
                    pipe = await orch.run()
                    print(f"[SCHEDULER] pipeline status={pipe.get('status')} errors={pipe.get('errors')}")
                except Exception as pipe_err:
                    print(f"[SCHEDULER] pipeline error: {pipe_err}")
                # Weekly ML retrain (Sunday)
                try:
                    from datetime import datetime
                    if datetime.utcnow().weekday() == 6 and getattr(app, "_weekly_day", None) != datetime.utcnow().date().isoformat():
                        from app.routes.ml import weekly_retrain
                        result = await weekly_retrain()
                        print(f"[SCHEDULER] weekly retrain: {result}")
                        try:
                            await orch.apm.learn()
                            print("[SCHEDULER] APM weekly learn done")
                        except Exception as learn_err:
                            print(f"[SCHEDULER] APM learn error: {learn_err}")
                        app._weekly_day = datetime.utcnow().date().isoformat()
                except Exception as retrain_err:
                    print(f"[SCHEDULER] retrain error: {retrain_err}")
            else:
                print(f"[SCHEDULER] skip APM session={session.get('session')}")
        except Exception as e:
            print(f"[SCHEDULER] error: {e}")
        try:
            from app.db.mongodb import get_db
            db = get_db()
            await db.scheduler_state.update_one(
                {"_id": "desk"},
                {"$set": {
                    "tick_at": datetime.utcnow(),
                    "sectors_at": getattr(app, "_sectors_refresh_at", None),
                    "stocks_day": getattr(app, "_stocks_refresh_day", None),
                    "brief_day": getattr(app, "_brief_day", None),
                    "report_day": getattr(app, "_report_day", None),
                    "weekly_day": getattr(app, "_weekly_day", None),
                }},
                upsert=True,
            )
        except Exception as state_err:
            print(f"[SCHEDULER] state error: {state_err}")
        await asyncio.sleep(interval)


async def _warm_models():
    """Load both models once the process is up, so the first desk request
    does not pay the Mongo read and the pickle load on the only worker."""
    try:
        from app.ml.model import ml_model
        from app.ml.trend_model import trend_predictor
        await ml_model.load_from_db()
        await trend_predictor.load_from_db()
        print("[ML] models warmed")
    except Exception as e:
        print(f"[ML] warm failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _scheduler_task
    await connect_db()
    asyncio.create_task(_warm_models())
    # Auto-refresh GLD/SLV after every stocks pipeline run
    try:
        from app.services.metals_refresh import install_metals_auto_refresh
        install_metals_auto_refresh()
        print("[METALS] auto-refresh hooked into stocks pipeline")
    except Exception as e:
        print(f"[METALS] auto-refresh hook failed: {e}")
    enabled = bool(getattr(app_settings, "INTERNAL_SCHEDULER", False))
    # also allow plain env string "1"/"true"
    env_flag = os.getenv("INTERNAL_SCHEDULER", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        enabled = True
    if enabled:
        _scheduler_task = asyncio.create_task(_positions_tick_loop())
    else:
        print("[SCHEDULER] INTERNAL_SCHEDULER disabled (set env INTERNAL_SCHEDULER=1 to enable)")
    yield
    if _scheduler_task:
        _scheduler_task.cancel()
        try:
            await _scheduler_task
        except asyncio.CancelledError:
            pass
    await close_db()

app = FastAPI(
    title="SwingLab API",
    description="Swing Trading Analysis & Multi-Agent AI System with APM v4.0",
    version="4.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


from fastapi import Request
from fastapi.responses import JSONResponse

@app.middleware("http")
async def desk_lock(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        path = request.url.path
        if path.startswith("/api/auth"):
            return await call_next(request)
        from app.routes.auth import WRITE_PREFIXES, auth_required, token_ok
        if auth_required() and any(path.startswith(p) for p in WRITE_PREFIXES):
            from app.config import settings
            cron = request.headers.get("x-cron-secret") or request.query_params.get("cron_secret")
            if settings.CRON_SECRET and cron == settings.CRON_SECRET:
                return await call_next(request)
            token = (request.headers.get("authorization") or "").replace("Bearer ", "")
            if not await token_ok(token):
                return JSONResponse({"detail": "Accesso richiesto"}, status_code=401)
    return await call_next(request)

app.include_router(auth_routes.router)
app.include_router(sectors.router, prefix="/api/sectors", tags=["Sectors"])
app.include_router(assets.router, prefix="/api/assets", tags=["Assets"])
app.include_router(scanner.router, prefix="/api/scanner", tags=["Scanner"])
app.include_router(targets.router, prefix="/api/targets", tags=["Targets"])
app.include_router(data.router, prefix="/api/data", tags=["Data"])
app.include_router(agents.router, prefix="/api/agents", tags=["Agents"])
app.include_router(settings.router, prefix="/api/settings", tags=["Settings"])
app.include_router(trades.router, prefix="/api/trades", tags=["Trades"])
app.include_router(ml.router)
app.include_router(system.router)
app.include_router(crash_deploy.router)
app.include_router(scheduler_routes.router)
app.include_router(metals_routes.router)
app.include_router(debug.router, prefix="/api/debug", tags=["Debug"])
app.include_router(telegram.router, prefix="/api/telegram", tags=["Telegram"])

@app.get("/")
def root():
    return {
        "app": "SwingLab",
        "description": "Swing Trading Analysis & Multi-Agent AI System with APM",
        "status": "ok",
        "version": "4.1.0",
        "features": {
            "multi_agent": True,
            "agents_count": 5,
            "apm_enabled": True,
            "ml_integration": True,
            "software_sl_tp": True,
            "positions_tick_23_5": True,
            "metals_gld_slv": True,
        }
    }

@app.get("/health")
def health():
    return {"status": "healthy", "time": datetime.utcnow().isoformat()}
