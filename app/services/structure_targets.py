"""
Structure-based targets in the style of Max Rea.
T1 = nearest POC / FVG close above
T2 = previous swing low turned resistance or Fib 0.618
T3 = range high or Fib 1.0
ATR is fallback and cap.
"""

def _f(value, default=0.0):
    try:
        return float(value or default)
    except (TypeError, ValueError):
        return default


def build_structure_targets(price: float, max_strategy: dict, atr: float) -> dict:
    """Return T1/T2/T3 from available structure, with ATR fallback."""
    if price <= 0:
        return {"t1": 0, "t2": 0, "t3": 0, "source": "none"}
    atr = atr or price * 0.02
    poc60 = (max_strategy.get("poc60") or {})
    poc = _f(poc60.get("poc"))
    vah = _f(poc60.get("vah"))
    plan = max_strategy.get("entry_plan") or {}
    high = _f(plan.get("range_high") or max_strategy.get("range_high"))
    low = _f(plan.get("base_low") or max_strategy.get("base_low") or price * 0.85)

    levels = []
    # T1 candidates: POC / VAH above price
    if poc > price:
        levels.append(("poc", poc))
    if vah > price:
        levels.append(("vah", vah))
    # Fib from low to high
    if high > low:
        rng = high - low
        for name, ratio in (("fib_618", 0.618), ("fib_786", 0.786), ("fib_100", 1.0)):
            level = low + rng * ratio
            if level > price:
                levels.append((name, level))
    # Previous swing high as resistance
    swing_high = _f(max_strategy.get("prior_swing_high"))
    if swing_high > price:
        levels.append(("swing_high", swing_high))

    levels.sort(key=lambda x: x[1])
    # Cap at 4x ATR
    cap = price + atr * 4.0
    usable = [(n, v) for n, v in levels if v <= cap]
    if not usable:
        usable = [("atr", price + atr * 2.0), ("atr", price + atr * 3.0), ("atr", price + atr * 4.0)]

    t1 = usable[0][1]
    t2 = usable[1][1] if len(usable) > 1 else t1 + atr
    t3 = usable[-1][1] if len(usable) > 2 else t2 + atr
    source = usable[0][0]
    return {
        "t1": round(t1, 2),
        "t2": round(t2, 2),
        "t3": round(t3, 2),
        "source": source,
        "levels": [{"name": n, "price": round(v, 2)} for n, v in usable[:4]],
    }


def rr_decision(entry: float, price: float, stop: float, t1: float, t2: float) -> dict:
    """
    Decide if a position should stay open.
    Remaining R/R to T1 and T2. Close if remaining R < 0.5 and price stalled.
    """
    if entry <= 0 or price <= 0 or stop <= 0:
        return {"action": "hold", "reason": "missing_data"}
    risk = max(0.01, entry - stop)
    gain = price - entry
    r_now = gain / risk
    rem_t1 = (t1 - price) / risk if t1 > price else 0
    rem_t2 = (t2 - price) / risk if t2 > price else 0
    # Close if we already captured good R and little left, or if broken
    if price <= stop:
        return {"action": "close", "reason": "stop_hit", "r_now": round(r_now, 2)}
    if r_now >= 2.0 and rem_t1 < 0.4:
        return {"action": "close", "reason": "t1_reached_low_remaining", "r_now": round(r_now, 2), "rem_t1": round(rem_t1, 2)}
    if rem_t1 < 0.3 and r_now > 0.5:
        return {"action": "tighten", "reason": "near_t1", "r_now": round(r_now, 2)}
    return {"action": "hold", "reason": "room_left", "r_now": round(r_now, 2), "rem_t1": round(rem_t1, 2), "rem_t2": round(rem_t2, 2)}


def scale_levels(entry: float, target: float = 0, buy: dict = None, current: float = 0) -> dict:
    """T1/T2/T3 at 40/70/100 of the Alpha target, else +6/+12/+25. Sizes 30/30/25."""
    buy = buy or {}
    entry = _f(entry)
    target = _f(target or buy.get("target"))
    current = _f(current)
    if entry <= 0:
        return {"t1": {}, "t2": {}, "t3": {}}
    if buy.get("adaptive_t1_pct"):
        pcts = (
            _f(buy.get("adaptive_t1_pct"), 6),
            _f(buy.get("adaptive_t2_pct"), 12),
            _f(buy.get("adaptive_t3_pct"), 25),
        )
        source = "adaptive"
    elif target > entry:
        dist = max(2.0, min(40.0, (target - entry) / entry * 100))
        pcts = (round(dist * 0.40, 2), round(dist * 0.70, 2), round(dist, 2))
        source = "alpha_target"
    else:
        pcts = (6.0, 12.0, 25.0)
        source = "default_scale"
    sizes = (30, 30, 25)
    out = {"source": source}
    for key, pct, size in zip(("t1", "t2", "t3"), pcts, sizes):
        price = round(entry * (1 + pct / 100), 2)
        span = price - entry
        progress = 0.0
        if span > 0 and current > 0:
            progress = max(0.0, min(100.0, (current - entry) / span * 100))
        reached = current >= price if current > 0 else False
        distance_pct = round((price - current) / current * 100, 2) if current > 0 else pct
        out[key] = {
            "price": price,
            "target_price": price,
            "pct": round(pct, 2),
            "size_pct": size,
            "progress": round(progress, 1),
            "reached": reached,
            "distance_pct": distance_pct,
        }
    return out

