"""
Short channel — metals and indices.
Generates short candidates when conditions are bearish.
"""
from datetime import datetime

SHORT_METALS = ("GLD", "SLV")
SHORT_INDICES = ("SPY", "QQQ", "IWM", "DIA", "RSP")
SHORT_UNIVERSE = SHORT_METALS + SHORT_INDICES


def build_short_candidates(market_ctx: dict, prices: dict, params: dict) -> list:
    """
    prices: {ticker: {price, rsi, ema20, ema50, change_pct}}
    Returns list of short candidates.
    """
    if not params.get("short_enabled", False):
        return []
    regime = (market_ctx.get("market_regime") or "").upper()
    detail = (market_ctx.get("regime_detail") or "").upper()
    # Only short in BEAR / CRASH or clear breakdown
    if regime not in ("BEAR", "CRASH") and "BEAR" not in detail:
        return []

    min_rsi = float(params.get("short_min_rsi", 55))
    max_notional = float(params.get("short_max_notional", 5000))
    candidates = []

    for ticker in SHORT_UNIVERSE:
        info = prices.get(ticker) or {}
        price = float(info.get("price") or 0)
        rsi = float(info.get("rsi") or 50)
        ema20 = float(info.get("ema20") or 0)
        ema50 = float(info.get("ema50") or 0)
        if price <= 0:
            continue
        # Breakdown: price below both EMAs and RSI not oversold
        below_emas = ema20 > 0 and ema50 > 0 and price < ema20 and price < ema50
        if not below_emas or rsi < min_rsi:
            continue
        # Stop above recent high proxy (ema20 * 1.02), target 8% down
        stop = round(ema20 * 1.02, 2) if ema20 else round(price * 1.05, 2)
        target = round(price * 0.92, 2)
        risk = stop - price
        reward = price - target
        rr = round(reward / risk, 2) if risk > 0 else 0
        if rr < 1.0:
            continue
        candidates.append({
            "ticker": ticker,
            "channel": "SHORT",
            "side": "short",
            "price": price,
            "stop_loss": stop,
            "target_price": target,
            "risk_reward": rr,
            "rsi": rsi,
            "notional_usd": max_notional,
            "setup_type": "short_breakdown",
            "confluence": min(90, 50 + (rsi - 50) + (5 if "CRASH" in regime else 0)),
            "conditional": False,
            "created_at": datetime.utcnow().isoformat(),
        })
    # Best first
    candidates.sort(key=lambda c: c["confluence"], reverse=True)
    slots = int(params.get("short_slots", 2))
    return candidates[:slots]
