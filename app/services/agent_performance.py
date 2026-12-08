"""
Agent performance — Max + Macro.
Valuta decisioni passate e restituisce hit rate / forward return.
"""
from datetime import datetime, timedelta
from app.db.mongodb import get_db


async def _price_at(db, ticker: str, as_of: datetime):
    """Ultimo close disponibile per ticker (daily bars)."""
    doc = await db.stock_bars.find_one({"ticker": ticker}, {"bars": 1})
    bars = (doc or {}).get("bars") or []
    if not bars:
        return None
    # bars are dicts with datetime/close or lists — handle common shapes
    last = bars[-1]
    if isinstance(last, dict):
        return float(last.get("close") or last.get("c") or 0) or None
    return None


async def evaluate_macro(db, lookback_days: int = 90) -> dict:
    cutoff_old = datetime.utcnow() - timedelta(days=5)
    cutoff_max = datetime.utcnow() - timedelta(days=lookback_days)
    col = db["agent_decisions_macro_analyst"]
    pending = await col.find({
        "agent": "macro_analyst",
        "type": "regime_assessment",
        "outcome": None,
        "created_at": {"$lte": cutoff_old, "$gte": cutoff_max},
    }).to_list(200)

    spy = await db.market_regime.find_one({"symbol": "SPY"})
    spy_now = float((spy or {}).get("price") or 0)

    evaluated = 0
    hits = 0
    returns = []

    for dec in pending:
        data = dec.get("data") or {}
        spy_then = float(data.get("spy_price") or data.get("price") or 0)
        regime = (data.get("regime") or data.get("detail") or "").upper()
        if spy_then <= 0 or spy_now <= 0:
            continue
        fwd = ((spy_now - spy_then) / spy_then) * 100
        # Hit: bullish regime and positive return, or bearish and negative
        bullish = any(k in regime for k in ("BULL", "RECOVERY", "UPTREND"))
        bearish = any(k in regime for k in ("BEAR", "CRASH", "DOWNTREND"))
        hit = (bullish and fwd > 0) or (bearish and fwd < 0) or (not bullish and not bearish and abs(fwd) < 2)
        outcome = {"forward_return_pct": round(fwd, 2), "hit": hit, "regime": regime}
        await col.update_one({"_id": dec["_id"]}, {"$set": {"outcome": outcome, "outcome_date": datetime.utcnow()}})
        evaluated += 1
        hits += int(hit)
        returns.append(fwd)

    # Aggregate already evaluated too
    all_done = await col.find({
        "agent": "macro_analyst",
        "outcome": {"$ne": None},
        "created_at": {"$gte": cutoff_max},
    }).to_list(500)
    for d in all_done:
        o = d.get("outcome") or {}
        if "forward_return_pct" in o:
            returns.append(o["forward_return_pct"])
            hits += int(o.get("hit", False))
            evaluated += 1

    n = len([r for r in returns])
    return {
        "agent": "macro_analyst",
        "evaluated": evaluated,
        "hit_rate": round(hits / evaluated * 100, 1) if evaluated else 0,
        "avg_forward_return": round(sum(returns) / len(returns), 2) if returns else 0,
        "lookback_days": lookback_days,
    }


async def evaluate_max(db, lookback_days: int = 90) -> dict:
    """Usa i piani Max con outcomes già calcolati, o segnali vecchi."""
    cutoff = datetime.utcnow() - timedelta(days=lookback_days)
    plans = await db.max_strategy_plans.find({
        "updated_at": {"$gte": cutoff},
        "outcomes": {"$exists": True},
    }).limit(100).to_list(100)

    hits = 0
    returns = []
    t1_hits = 0
    n = 0

    for p in plans:
        outcomes = p.get("outcomes") or {}
        # outcomes can be dict with keys like t1_hit, max_return, etc.
        if isinstance(outcomes, dict):
            fwd = outcomes.get("forward_return_pct") or outcomes.get("return_pct") or outcomes.get("max_return_pct")
            t1 = outcomes.get("t1_hit") or outcomes.get("target1_hit")
            if fwd is not None:
                returns.append(float(fwd))
                n += 1
                if float(fwd) > 0:
                    hits += 1
            if t1:
                t1_hits += 1

    return {
        "agent": "max_strategy",
        "plans_with_outcomes": len(plans),
        "evaluated": n,
        "hit_rate": round(hits / n * 100, 1) if n else 0,
        "t1_hit_rate": round(t1_hits / len(plans) * 100, 1) if plans else 0,
        "avg_forward_return": round(sum(returns) / len(returns), 2) if returns else 0,
        "lookback_days": lookback_days,
    }


async def run_performance_job(lookback_days: int = 90) -> dict:
    db = get_db()
    try:
        macro = await evaluate_macro(db, lookback_days)
    except Exception as e:
        macro = {"error": str(e)}
    try:
        max_ = await evaluate_max(db, lookback_days)
    except Exception as e:
        max_ = {"error": str(e)}
    result = {
        "macro": macro,
        "max": max_,
        "computed_at": datetime.utcnow().isoformat(),
    }
    try:
        await db.agent_performance.replace_one(
            {"_id": "latest"},
            {"_id": "latest", **result},
            upsert=True,
        )
    except Exception as e:
        result["save_error"] = str(e)
    return result


async def get_performance() -> dict:
    db = get_db()
    doc = await db.agent_performance.find_one({"_id": "latest"}) or {}
    doc.pop("_id", None)
    return doc or {"macro": {}, "max": {}, "computed_at": None}
