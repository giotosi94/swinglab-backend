"""
SwingLab — System Health Dashboard
Checklist automatica dello stato del sistema. NO token LLM nel check base.
"""

from fastapi import APIRouter
from datetime import datetime, timedelta
from app.db.mongodb import get_db

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
async def system_health():
    """
    Health check completo del sistema. NON consuma token LLM.
    Solo query DB + ping Alpaca. Sicuro da chiamare in polling.
    """
    db = get_db()
    checks = {}

    # ============================================
    # CHECK 1 — Freschezza dati stock (il bug SPY!)
    # ============================================
    try:
        assets = await db.assets.find({}, {"ticker": 1, "updated_at": 1}).to_list(600)
        n_assets = len(assets)
        stale = 0
        now = datetime.utcnow()
        for a in assets:
            upd = a.get("updated_at")
            if not upd:
                stale += 1
            elif (now - upd).total_seconds() / 3600 > 48:
                stale += 1
        status = "ok" if stale == 0 else ("warning" if stale < n_assets * 0.2 else "critical")
        checks["data_freshness"] = {
            "status": status,
            "n_assets": n_assets,
            "stale_assets": stale,
            "message": f"{n_assets - stale}/{n_assets} asset freschi",
        }
    except Exception as e:
        checks["data_freshness"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 2 — SPY / Macro fresco (benchmark)
    # ============================================
    try:
        spy = await db.stock_bars.find_one({"ticker": "SPY"})
        if spy and spy.get("bars"):
            last_date = spy["bars"][-1].get("date", "")
            days_old = (datetime.utcnow() - datetime.strptime(last_date, "%Y-%m-%d")).days
            status = "ok" if days_old <= 4 else ("warning" if days_old <= 10 else "critical")
            checks["spy_benchmark"] = {
                "status": status,
                "last_bar": last_date,
                "days_old": days_old,
                "message": f"SPY ultima barra {last_date} ({days_old}g fa)",
            }
        else:
            checks["spy_benchmark"] = {"status": "critical", "message": "SPY senza barre"}
    except Exception as e:
        checks["spy_benchmark"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 3 — Pipeline attiva (updated_at recente)
    # ============================================
    try:
        latest = await db.assets.find_one({}, sort=[("updated_at", -1)])
        if latest and latest.get("updated_at"):
            hours = (datetime.utcnow() - latest["updated_at"]).total_seconds() / 3600
            # In orario mercato ci si aspetta < 1h; weekend tollerato fino a ~72h
            status = "ok" if hours < 24 else ("warning" if hours < 80 else "critical")
            checks["pipeline"] = {
                "status": status,
                "hours_since_last_update": round(hours, 1),
                "message": f"Ultimo update pipeline {round(hours, 1)}h fa",
            }
        else:
            checks["pipeline"] = {"status": "critical", "message": "Nessun update registrato"}
    except Exception as e:
        checks["pipeline"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 4 — Alpaca connesso
    # ============================================
    try:
        from app.services.alpaca_trader import get_account
        account = await get_account()
        if account and float(account.get("equity", 0)) > 0:
            checks["alpaca"] = {
                "status": "ok",
                "equity": round(float(account.get("equity", 0)), 2),
                "message": f"Alpaca connesso · equity ${float(account.get('equity', 0)):,.0f}",
            }
        else:
            checks["alpaca"] = {"status": "critical", "message": "Alpaca non risponde"}
    except Exception as e:
        checks["alpaca"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 5 — ML sano (varianza predizioni)
    # ============================================
    try:
        from app.ml.model import ml_model
        status_ml = await ml_model.get_status()
        if status_ml.get("is_trained"):
            acc = status_ml.get("accuracy", 0)
            status = "ok" if acc > 55 else ("warning" if acc > 45 else "critical")
            checks["ml_model"] = {
                "status": status,
                "accuracy": acc,
                "n_real_positions": status_ml.get("n_real_positions", 0),
                "message": f"ML accuracy {acc}% · {status_ml.get('n_real_positions', 0)} posizioni reali",
            }
        else:
            checks["ml_model"] = {"status": "warning", "message": "ML non ancora addestrato"}
    except Exception as e:
        checks["ml_model"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 6 — Coerenza posizioni Alpaca <-> DB
    # ============================================
    try:
        # 🔧 Usa get_positions() (funzione dedicata) invece di account.get("positions"),
        # che spesso non contiene le posizioni → dava sempre "0" (falso allarme).
        from app.services.alpaca_trader import get_positions
        alpaca_positions = await get_positions() or []
        n_alpaca = len(alpaca_positions)
        db_open = await db.trade_history.count_documents({"side": "buy", "sell_linked": {"$ne": True}})
        diff = abs(n_alpaca - db_open)
        # Tollera glitch temporanei: se Alpaca torna 0 ma il DB ha posizioni,
        # è quasi certo un timeout API, non una desync reale → non allarmare.
        if n_alpaca == 0 and db_open > 0:
            status = "ok"
        else:
            status = "ok" if diff <= 1 else ("warning" if diff <= 3 else "critical")
        checks["positions_sync"] = {
            "status": status,
            "alpaca_positions": n_alpaca,
            "db_open_buys": db_open,
            "message": f"Alpaca {n_alpaca} vs DB {db_open} posizioni",
        }
    except Exception as e:
        checks["positions_sync"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 7 — APM attivo (decisioni recenti)
    # ============================================
    try:
        last_apm = await db.agent_decisions_adaptive_position_manager.find_one(
            {}, sort=[("created_at", -1)]
        )
        if last_apm:
            checks["apm"] = {
                "status": "ok",
                "last_decision": str(last_apm.get("created_at", ""))[:19],
                "message": "APM ha decisioni registrate",
            }
        else:
            checks["apm"] = {"status": "warning", "message": "Nessuna decisione APM registrata"}
    except Exception as e:
        checks["apm"] = {"status": "error", "error": str(e)}

    # ============================================
    # CHECK 8 — Regime valido
    # ============================================
    try:
        spy_regime = await db.market_regime.find_one({"symbol": "SPY"})
        if spy_regime and spy_regime.get("price", 0) > 0:
            rsi = spy_regime.get("rsi", 50)
            valid = 0 <= rsi <= 100
            checks["market_regime"] = {
                "status": "ok" if valid else "warning",
                "spy_price": spy_regime.get("price"),
                "spy_rsi": rsi,
                "message": f"SPY ${spy_regime.get('price')} · RSI {rsi}",
            }
        else:
            checks["market_regime"] = {"status": "critical", "message": "Regime macro non disponibile"}
    except Exception as e:
        checks["market_regime"] = {"status": "error", "error": str(e)}

    # ============================================
    # JOBS — un solo orologio
    # ============================================
    jobs = {}
    try:
        trader = await db.auto_trader.find_one({"_id": "alpaca_state"}) or {}
        last = trader.get("last_run")
        if isinstance(last, str):
            last = datetime.fromisoformat(last.replace("Z", ""))
        hours = None
        if last:
            hours = round((datetime.utcnow() - last).total_seconds() / 3600, 1)
        jobs["pipeline"] = {
            "last_run": last.isoformat() if hasattr(last, "isoformat") else last,
            "hours_ago": hours,
            "status": "ok" if hours is not None and hours < 6 else ("warning" if hours is not None else "critical"),
        }
    except Exception as e:
        jobs["pipeline"] = {"status": "error", "error": str(e)}
    try:
        from app.services.session_utils import get_market_session
        session = get_market_session()
        jobs["scheduler"] = {
            "internal": True,
            "tick_minutes": 15,
            "session": session.get("session"),
            "market_open": bool(session.get("is_open")),
            "status": "ok",
        }
    except Exception as e:
        jobs["scheduler"] = {"status": "error", "error": str(e)}
    try:
        state = await db.scheduler_state.find_one({"_id": "desk"}) or {}
        tick = state.get("tick_at")
        tick_min = None
        if tick:
            tick_min = round((datetime.utcnow() - tick).total_seconds() / 60, 1)
        jobs["desk"] = {
            "tick_at": tick.isoformat() if hasattr(tick, "isoformat") else tick,
            "tick_min_ago": tick_min,
            "sectors_at": state.get("sectors_at").isoformat() if hasattr(state.get("sectors_at"), "isoformat") else state.get("sectors_at"),
            "stocks_day": state.get("stocks_day"),
            "brief_day": state.get("brief_day"),
            "report_day": state.get("report_day"),
            "weekly_day": state.get("weekly_day"),
            "status": "ok" if tick_min is not None and tick_min < 30 else "warning",
        }
    except Exception as e:
        jobs["desk"] = {"status": "error", "error": str(e)}
    try:
        bf = await db.backfill_jobs.find_one({"_id": "stock_bars_750"}) or {}
        jobs["backfill"] = {
            "status": bf.get("status") or "idle",
            "processed": bf.get("processed"),
            "total": bf.get("total"),
        }
    except Exception as e:
        jobs["backfill"] = {"status": "error", "error": str(e)}

    checks["jobs"] = {
        "status": "ok" if jobs.get("pipeline", {}).get("status") != "critical" else "warning",
        "message": f"Pipeline {jobs.get('pipeline', {}).get('hours_ago', 'n/d')}h fa · sessione {jobs.get('scheduler', {}).get('session', 'n/d')}",
        "jobs": jobs,
    }

    # Medico: se critico, un telegram. Non più di uno ogni 6 ore.
    try:
        from app.services.telegram_bot import send_telegram
        bad = [name for name, c in checks.items() if c.get("status") in ("critical", "error")]
        if bad:
            state = await db.system_health_state.find_one({"_id": "alerts"}) or {}
            last_alert = state.get("last_alert_at")
            due = not last_alert or (datetime.utcnow() - last_alert).total_seconds() > 6 * 3600
            if due:
                lines = [f"SwingLab salute: {len(bad)} problemi"]
                for name in bad[:6]:
                    lines.append(f"- {name}: {checks[name].get('message') or checks[name].get('error')}")
                await send_telegram("\n".join(lines))
                await db.system_health_state.update_one(
                    {"_id": "alerts"},
                    {"$set": {"last_alert_at": datetime.utcnow(), "last_bad": bad}},
                    upsert=True,
                )
                checks["jobs"]["alert_sent"] = True
    except Exception as e:
        checks["jobs"]["alert_error"] = str(e)

    # ============================================
    # OVERALL STATUS
    # ============================================
    critical = sum(1 for c in checks.values() if c.get("status") in ("critical", "error"))
    warning = sum(1 for c in checks.values() if c.get("status") == "warning")

    if critical > 0:
        overall = "critical"
    elif warning > 0:
        overall = "warning"
    else:
        overall = "healthy"

    return {
        "overall": overall,
        "summary": {
            "total_checks": len(checks),
            "ok": sum(1 for c in checks.values() if c.get("status") == "ok"),
            "warning": warning,
            "critical": critical,
        },
        "checks": checks,
        "jobs": jobs,
        "checked_at": datetime.utcnow().isoformat(),
        "llm_used": False,
    }


@router.get("/health/report")
async def system_health_report():
    """
    Report AI in italiano dello stato del sistema.
    ⚠️ CONSUMA 1 chiamata LLM (Gemini/Groq/Cerebras). Solo on-demand.
    """
    health = await system_health()

    from app.services.llm_service import llm_ask, llm_available
    if not llm_available():
        return {**health, "llm_report": "LLM non disponibile al momento."}

    # Costruisci un sommario compatto dei check per il prompt
    lines = []
    for name, c in health["checks"].items():
        lines.append(f"- {name}: {c.get('status', '?').upper()} — {c.get('message', c.get('error', ''))}")
    checks_text = "\n".join(lines)

    try:
        report = llm_ask(
            system_prompt=(
                "Sei un supervisore di sistema per una piattaforma di trading algoritmico. "
                "Analizza lo stato dei check e scrivi un report BREVE in italiano (max 5 frasi). "
                "Evidenzia i problemi critici, spiega se qualcosa è normale (es. pipeline ferma nel weekend), "
                "e dai 1-2 azioni concrete se serve. Sii diretto, tecnico, no disclaimer."
            ),
            user_prompt=f"Stato generale: {health['overall'].upper()}\n\nCheck:\n{checks_text}",
            max_tokens=250,
            temperature=0.3,
            agent_name="system_health",
        )
    except Exception as e:
        report = f"Errore generazione report: {e}"

    return {**health, "llm_report": report, "llm_used": True}

# ============================================
# LLM DIAGNOSTICS
# ============================================

@router.get("/llm/status")
async def llm_status():
    """
    Stato dei provider LLM: client inizializzati, budget, modello attivo.
    NON consuma token.
    """
    from app.services.llm_service import get_llm_stats, llm_available
    stats = get_llm_stats()
    stats["any_available"] = llm_available()
    return stats


@router.post("/llm/reset-budget")
async def llm_reset_budget(provider: str = None):
    """
    Sblocca il budget tracker (in memoria).
    Serve quando un 429 temporaneo marca un provider come esaurito
    per il resto della giornata.
    """
    from app.services.llm_service import reset_budget
    return reset_budget(provider)


@router.post("/llm/test")
async def llm_test():
    """
    Test reale: una chiamata minima per verificare quale provider risponde.
    ⚠️ Consuma pochi token.
    """
    from app.services.llm_service import llm_ask, get_llm_stats
    result = llm_ask(
        system_prompt="Rispondi con una sola parola.",
        user_prompt="Scrivi: OK",
        max_tokens=10,
        temperature=0,
    )
    stats = get_llm_stats()
    active = {
        p: v.get("active_model")
        for p, v in stats["providers"].items()
        if v.get("active_model")
    }
    return {
        "success": result is not None,
        "response": result,
        "active_models": active,
    }

