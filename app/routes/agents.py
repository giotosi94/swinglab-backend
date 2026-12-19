from fastapi import APIRouter, Query
from app.agents.orchestrator import Orchestrator
from app.agents.shared_brain import brain
from datetime import datetime, timedelta

router = APIRouter()

_orch = None

def _get_orch():
    global _orch
    if _orch is None:
        _orch = Orchestrator()
    return _orch


def _get_agent(agent_name: str):
    orch = _get_orch()
    agent = orch.agents.get(agent_name)
    if agent is None and agent_name == "adaptive_position_manager":
        agent = orch.apm
    return agent


@router.get("/status")
async def agents_status():
    orch = _get_orch()
    status = await orch.get_status()
    status["shared_brain"] = await brain.get_full_state()
    return status


@router.api_route("/run", methods=["GET", "POST"])
async def run_pipeline():
    orch = _get_orch()
    return await orch.run()


LEARN_ALL_ENABLED = True


@router.post("/learn")
async def learn_all(force: bool = False):
    if not LEARN_ALL_ENABLED and not force:
        return {
            "status": "disabled",
            "message": "Learning Loop disabilitato. Usa force=true per forzare.",
        }
    orch = _get_orch()
    results = await orch.learn_all()
    return {"status": "ok", "results": results}


@router.get("/brain")
async def get_brain():
    return await brain.get_full_state()


@router.get("/performance")
async def agents_performance():
    try:
        from app.services.agent_performance import get_performance
        return await get_performance()
    except Exception as e:
        return {"error": str(e)}


@router.api_route("/performance/run", methods=["GET", "POST"])
async def agents_performance_run(lookback_days: int = 90):
    import asyncio
    from app.services.agent_performance import run_performance_job
    asyncio.create_task(run_performance_job(lookback_days=lookback_days))
    return {"status": "started", "lookback_days": lookback_days, "message": "Calcolo in background. Controlla /api/agents/performance tra 30-60s"}


@router.post("/professional-report")
async def professional_report(force: bool = False):
    from app.services.professional_report import generate_and_save_if_needed
    try:
        market = await brain.get_market() or {}
        ctx = {
            "regime": market.get("regime"),
            "regime_detail": market.get("regime_detail"),
            "confidence": market.get("confidence"),
            "exposure_multiplier": market.get("exposure_multiplier"),
            "breadth_pct": market.get("breadth_pct"),
            "volatility": market.get("volatility"),
            "leadership": market.get("leadership"),
            "rotation": market.get("rotation"),
            "focus_sectors": market.get("focus_sectors") or [],
            "avoid_sectors": market.get("avoid_sectors") or [],
        }
        result = await generate_and_save_if_needed(ctx, force=force)
        return {"status": "ok", "result": result}
    except Exception as e:
        return {"status": "error", "error": str(e)}


@router.get("/market-brief")
async def get_market_brief_route():
    from app.services.market_brief import get_market_brief
    try:
        return await get_market_brief()
    except Exception as e:
        return {"error": str(e)}


@router.post("/market-brief")
async def generate_market_brief_route(force: bool = False):
    from app.services.market_brief import generate_and_save_market_brief
    try:
        result = await generate_and_save_market_brief(force=force)
        return {"status": "ok", "result": result}
    except Exception as e:
        return {"status": "error", "error": str(e)}


# ── Agent params (needed by TradingChannels for Max / Trend toggles) ──

@router.get("/{agent_name}/params")
async def agent_params(agent_name: str):
    agent = _get_agent(agent_name)
    if agent is None:
        return {"error": f"Unknown agent {agent_name}", "params": {}}
    try:
        params = await agent.get_params()
        return {"agent": agent_name, "params": params}
    except Exception as e:
        return {"error": str(e), "params": {}}


@router.post("/{agent_name}/set-param")
async def agent_set_param(agent_name: str, key: str = Query(...), value: str = Query(...)):
    agent = _get_agent(agent_name)
    if agent is None:
        return {"error": f"Unknown agent {agent_name}"}
    try:
        coerced = value
        if value.lower() in ("true", "1", "yes", "on"):
            coerced = True
        elif value.lower() in ("false", "0", "no", "off"):
            coerced = False
        else:
            try:
                if "." in value:
                    coerced = float(value)
                else:
                    coerced = int(value)
            except ValueError:
                pass

        current = await agent.get_params()
        current[key] = coerced
        version = await agent.save_params(current, reason=f"manual_set_{key}")
        return {
            "status": "ok",
            "agent": agent_name,
            "key": key,
            "value": coerced,
            "param_version": version,
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}




@router.get("/{agent_name}/param-history")
async def agent_param_history(agent_name: str, limit: int = 20):
    agent = _get_agent(agent_name)
    if agent is None or not hasattr(agent, "get_param_history"):
        return {"agent": agent_name, "history": []}
    history = await agent.get_param_history(limit=limit)
    return {"agent": agent_name, "history": history}


@router.get("/{agent_name}/guardrail")
async def agent_guardrail(agent_name: str):
    agent = _get_agent(agent_name)
    if agent is None or not hasattr(agent, "get_learn_baseline"):
        return {"agent": agent_name, "baseline": None}
    baseline = await agent.get_learn_baseline()
    return {"agent": agent_name, "baseline": baseline or None}

@router.get("/{agent_name}/decisions")
async def agent_decisions(agent_name: str, limit: int = 20):
    agent = _get_agent(agent_name)
    if agent is None:
        return {"error": f"Unknown agent {agent_name}", "decisions": []}
    if not hasattr(agent, "get_recent_decisions"):
        return {"agent": agent_name, "decisions": []}
    decisions = await agent.get_recent_decisions(limit=limit)
    return {"agent": agent_name, "decisions": decisions}


# ── APM ──

def _normalize_apm_decision(d: dict) -> dict:
    data = d.get("data") if isinstance(d.get("data"), dict) else {}
    decision = (
        d.get("decision")
        or data.get("decision")
        or data.get("action")
        or d.get("type")
        or "HOLD"
    )
    decision_u = str(decision).upper().replace(" ", "_")
    aliases = {
        "POSITION_HOLD": "HOLD",
        "HOLD_POSITION": "HOLD",
        "SCALE": "SCALE_OUT",
        "SCALEOUT": "SCALE_OUT",
        "TIGHTEN": "TIGHTEN_STOP",
        "TIGHTEN_STOP_LOSS": "TIGHTEN_STOP",
        "CLOSE": "EXIT",
        "SELL": "EXIT",
        "URGENT_EXIT": "EXIT",
    }
    decision_u = aliases.get(decision_u, decision_u)
    if decision_u not in ("HOLD", "EXIT", "SCALE_OUT", "TIGHTEN_STOP", "SKIP"):
        if str(decision).upper() in ("HOLD", "EXIT", "SCALE_OUT", "TIGHTEN_STOP", "SKIP"):
            decision_u = str(decision).upper()

    ticker = (
        d.get("ticker")
        or data.get("ticker")
        or data.get("symbol")
        or d.get("symbol")
        or "—"
    )
    pnl = d.get("current_pnl_pct")
    if pnl is None:
        pnl = d.get("pnl_pct")
    if pnl is None:
        pnl = data.get("current_pnl_pct", data.get("pnl_pct"))
    try:
        pnl = float(pnl) if pnl is not None else None
    except (TypeError, ValueError):
        pnl = None

    reason = d.get("reason") or d.get("reasoning") or data.get("reason") or data.get("reasoning") or ""
    action_taken = d.get("action_taken")
    if action_taken is None:
        action_taken = bool(data.get("action_taken")) or decision_u in ("EXIT", "SCALE_OUT", "TIGHTEN_STOP")

    created = d.get("created_at")
    if hasattr(created, "isoformat"):
        created = created.isoformat()

    return {
        "id": str(d.get("_id", "")),
        "ticker": str(ticker).upper() if ticker else "—",
        "decision": decision_u,
        "reason": reason,
        "current_pnl_pct": pnl,
        "action_taken": bool(action_taken) and decision_u != "HOLD",
        "state_snapshot": d.get("state_snapshot") or data.get("state_snapshot"),
        "created_at": created,
    }


@router.get("/apm/position-targets")
async def apm_position_targets():
    """T1/T2/T3 scale-out 30/30/25 for each open position."""
    from app.db.mongodb import get_db
    from app.services.alpaca_trader import get_positions
    from app.services.structure_targets import scale_levels, structural_ladder, position_strategy

    db = get_db()
    positions = await get_positions() or []
    out = []
    for pos in positions:
        symbol = pos.get("symbol")
        if not symbol:
            continue
        entry = float(pos.get("avg_entry_price") or 0)
        current = float(pos.get("current_price") or 0)
        raw_qty = float(pos.get("qty") or 0)
        qty = abs(raw_qty)
        side = "short" if raw_qty < 0 else "long"
        pnl_pct = float(pos.get("unrealized_plpc") or 0) * 100
        buy = await db.trade_history.find_one(
            {"ticker": symbol, "side": "buy", "sell_linked": {"$ne": True}},
            sort=[("date", -1)],
        ) or {}
        trailing = await db.trailing_stops.find_one({"ticker": symbol})
        stop = float(buy.get("stop_loss") or 0)
        trail = float((trailing or {}).get("stop_price") or 0)
        if trail > stop:
            stop = trail
        strategy = position_strategy(symbol, buy)
        if symbol == "SPY":
            out.append({
                "ticker": symbol,
                "entry_price": round(entry, 2),
                "current_price": round(current, 2),
                "pnl_pct": round(pnl_pct, 2),
                "qty": qty,
                "stop_loss": 0,
                "original_target": 0,
                "setup_type": "crash_deploy",
                "strategy": strategy,
                "confluence": 0,
                "is_adaptive": False,
                "last_target_hit": 0,
                "partial_scaled_out": False,
                "targets": {},
            })
            continue
        doc = await db.stock_bars.find_one({"ticker": symbol}, {"bars": {"$slice": -1000}})
        use_chart = strategy in ("MAX", "SHORT")
        ladder = structural_ladder((doc or {}).get("bars") or [], current, entry, side) if use_chart else {"source": "none"}
        if ladder.get("source") != "structure":
            ladder = scale_levels(entry, buy.get("target") or 0, buy, current)
        targets = {key: ladder.get(key) or {} for key in ("t1", "t2", "t3", "moon")}
        hit = int(buy.get("last_target_hit") or 0)
        for index, key in enumerate(("t1", "t2", "t3", "moon"), start=1):
            slot = targets.get(key) or {}
            if slot:
                slot["taken"] = hit >= index
                slot.pop("label", None)
        finale = (targets.get("moon") or targets.get("t3") or {}).get("price") or float(buy.get("target") or 0)
        out.append({
            "ticker": symbol,
            "entry_price": round(entry, 2),
            "current_price": round(current, 2),
            "pnl_pct": round(pnl_pct, 2),
            "qty": qty,
            "stop_loss": round(stop, 2),
            "original_target": finale,
            "setup_type": buy.get("setup_type") or "unknown",
            "strategy": strategy,
            "confluence": buy.get("confluence") or 0,
            "is_adaptive": ladder.get("source") == "structure",
            "last_target_hit": int(buy.get("last_target_hit") or 0),
            "partial_scaled_out": bool(buy.get("partial_scaled_out")),
            "targets": targets,
            "fib_1272": ladder.get("fib_1272"),
            "fib_1618": ladder.get("fib_1618"),
            "highs": ladder.get("highs"),
            "source": ladder.get("source"),
        })
    return {"positions": out, "count": len(out)}


@router.get("/apm-history")
async def apm_decisions(limit: int = 30):
    from app.db.mongodb import get_db
    db = get_db()
    col = db["agent_decisions_adaptive_position_manager"]
    raw = await col.find().sort("created_at", -1).to_list(limit)
    decisions = [_normalize_apm_decision(d) for d in raw]
    return {"decisions": decisions}


@router.get("/apm/status")
async def apm_status():
    from app.db.mongodb import get_db
    db = get_db()
    params_doc = await db.agent_memory_adaptive_position_manager.find_one({"_id": "params"})
    return {
        "enabled": params_doc.get("apm_enabled", True) if params_doc else True,
        "interval_hours": params_doc.get("apm_check_interval_hours", 3) if params_doc else 3,
        "params": params_doc or {},
    }


@router.get("/apm/summary")
async def apm_summary(days: int = 7):
    from app.db.mongodb import get_db
    db = get_db()
    col = db["agent_decisions_adaptive_position_manager"]
    cutoff = datetime.utcnow() - timedelta(days=days)
    raw = await col.find({"created_at": {"$gte": cutoff}}).to_list(500)
    decisions = [_normalize_apm_decision(d) for d in raw]
    counts = {"HOLD": 0, "EXIT": 0, "SCALE_OUT": 0, "TIGHTEN_STOP": 0, "SKIP": 0, "OTHER": 0}
    actions = 0
    for d in decisions:
        key = d.get("decision") or "OTHER"
        if key in counts:
            counts[key] += 1
        else:
            counts["OTHER"] += 1
        if d.get("action_taken") or key in ("EXIT", "SCALE_OUT", "TIGHTEN_STOP"):
            actions += 1
    return {
        "days": days,
        "total_decisions": len(decisions),
        "actions_taken": actions,
        "by_decision": counts,
        "counts": counts,
        "holds": counts["HOLD"],
        "exits": counts["EXIT"],
        "scale_outs": counts["SCALE_OUT"],
        "tightens": counts["TIGHTEN_STOP"],
    }


@router.post("/apm/learn")
async def apm_learn():
    orch = _get_orch()
    try:
        result = await orch.apm.learn()
        return {"status": "ok", "learning_result": result}
    except Exception as e:
        return {"status": "error", "error": str(e)}


@router.post("/apm/force-run")
async def apm_force_run():
    orch = _get_orch()
    try:
        from app.services.alpaca_trader import get_positions
        positions = await get_positions() or []
        market = await brain.get_market() or {}
        result = await orch.apm.analyze({
            "market_context": market,
            "positions": positions,
            "force": True,
        })
        return {"status": "ok", "result": result}
    except Exception as e:
        return {"status": "error", "error": str(e)}



@router.get("/dps/status")
async def dps_status():
    """Live DPS and Kelly status for the trades page."""
    from app.db.mongodb import get_db
    from app.agents.risk_manager import RiskManager
    db = get_db()
    rm = RiskManager()
    params = await rm.get_params()
    min_trades = int(params.get("kelly_min_trades", 20) or 20)
    factor = float(params.get("kelly_fractional_factor", 0.25) or 0.25)
    sells = await db.trade_history.find(
        {"side": "sell", "pnl_pct": {"$exists": True}}
    ).sort("date", -1).limit(100).to_list(100)
    n = len(sells)
    wins = [float(t.get("pnl_pct") or 0) for t in sells if float(t.get("pnl_pct") or 0) > 0]
    losses = [abs(float(t.get("pnl_pct") or 0)) for t in sells if float(t.get("pnl_pct") or 0) < 0]
    win_rate = round(len(wins) / n * 100, 1) if n else 0
    avg_win = round(sum(wins) / len(wins), 2) if wins else 0
    avg_loss = round(sum(losses) / len(losses), 2) if losses else 0
    active = n >= min_trades and avg_win > 0
    kelly_pct = 0.0
    fractional = 0.0
    multiplier = 1.0
    if active:
        wr = len(wins) / n
        kelly_pct = (wr * avg_win - (1 - wr) * avg_loss) / avg_win
        fractional = max(0, kelly_pct * factor)
        if fractional <= 0:
            multiplier = 0.5
        elif fractional < 0.05:
            multiplier = 0.5 + (fractional / 0.05) * 0.5
        elif fractional < 0.15:
            multiplier = 1.0 + ((fractional - 0.05) / 0.10) * 0.5
        else:
            multiplier = 1.5
    approved = await db.agent_decisions_risk_manager.find(
        {"type": "approved"}
    ).sort("created_at", -1).limit(30).to_list(30)
    history = []
    dist = {}
    for row in approved:
        d = (row.get("details") or {})
        mult = d.get("dps_multiplier") or d.get("multiplier") or 1
        history.append({
            "ticker": row.get("ticker") or d.get("ticker"),
            "notional": d.get("notional_usd") or d.get("notional"),
            "confluence": d.get("confluence") or d.get("score"),
            "rr": d.get("risk_reward") or d.get("rr"),
            "dps": mult,
            "kelly": d.get("kelly_multiplier") or multiplier,
            "date": (row.get("created_at").isoformat() if hasattr(row.get("created_at"), "isoformat") else row.get("created_at")),
        })
        key = f"{round(float(mult), 1)}"
        dist[key] = dist.get(key, 0) + 1
    equity = 0.0
    regime = 1.0
    try:
        from app.services.alpaca_trader import get_account
        account = await get_account() or {}
        equity = float(account.get("equity") or 0)
    except Exception:
        equity = 0.0
    try:
        market = await db.market_context.find_one({"_id": "latest"}) or {}
        regime = float((market.get("market_regime") or market).get("exposure_multiplier") or market.get("exposure_multiplier") or 1.0)
    except Exception:
        regime = 1.0
    risk_pct = float(params.get("risk_pct_per_trade", 2.0) or 2.0)
    risk_usd = round(equity * (risk_pct / 100) * regime, 0)
    return {
        "params": {
            "kelly_min_trades": min_trades,
            "kelly_fractional_factor": factor,
            "dps_enabled": bool(params.get("dps_enabled", True)),
            "kelly_enabled": bool(params.get("kelly_enabled", True)),
        },
        "kelly_status": {
            "active": active and bool(params.get("kelly_enabled", True)),
            "trades_needed": max(0, min_trades - n),
            "n_trades": n,
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "kelly_pct": round(kelly_pct * 100, 1),
            "fractional_kelly": round(fractional * 100, 1),
            "current_multiplier": round(multiplier, 2),
        },
        "current_risk_report": {
            "position_size_pct": params.get("position_size_pct", 18),
            "kelly_multiplier": round(multiplier, 2),
            "final_multiplier": round(regime, 2),
            "risk_pct_per_trade": risk_pct,
            "risk_per_trade_usd": risk_usd,
            "equity": equity,
        },
        "true_kelly": {
            "raw_pct": round(kelly_pct * 100, 1),
            "fractional_pct": round(fractional * 100, 1),
            "raw_usd": round(equity * kelly_pct, 0) if equity else 0,
            "fractional_usd": round(equity * fractional, 0) if equity else 0,
            "used_as": "multiplier",
            "multiplier": round(multiplier, 2),
        },
        "sizing_history": history,
        "multipliers_distribution": dist,
        "stats": {"avg_dps_multiplier": 1, "avg_kelly_multiplier": round(multiplier, 2)},
    }

