"""
Structure-based targets in the style of Max Rea.
T1 = nearest POC / FVG close above
T2 = previous swing low turned resistance or Fib 0.618
T3 = range high or Fib 1.0
ATR is fallback and cap.
"""

def position_strategy(symbol: str, buy: dict = None) -> str:
    """Which book opened the position. SPY is the crash-deploy hold."""
    if (symbol or "").upper() == "SPY":
        return "CRASH DEPLOY"
    buy = buy or {}
    channel = str(buy.get("channel") or "").upper()
    if channel in ("MAX", "ALPHA", "TREND", "SHORT"):
        return channel
    setup = str(buy.get("setup_type") or "").lower()
    if setup.startswith("max"):
        return "MAX"
    if setup.startswith("trend"):
        return "TREND"
    if "short" in setup:
        return "SHORT"
    agent = str(buy.get("agent") or "").lower()
    if "max" in agent:
        return "MAX"
    if "alpha" in agent:
        return "ALPHA"
    if setup and setup not in ("unknown", "neutral", ""):
        return "ALPHA"
    return ""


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


def structural_ladder(bars, price: float = 0, entry: float = 0) -> dict:
    """
    Weekly upside map.
    Nearest POC, unfilled inefficiency close, swing low under the prior highs,
    then those highs. Past the highs: Fibonacci 1.272 and 1.618 of that leg.
    """
    rows = _bars(bars)
    current = price or (rows[-1]["c"] if rows else 0)
    entry = entry or current
    if len(rows) < 30 or current <= 0:
        return {"source": "none", "t1": {}, "t2": {}, "t3": {}}
    weekly = _weekly(rows)
    frame = weekly if len(weekly) >= 30 else rows
    highs = [row["h"] for row in frame]
    lows = [row["l"] for row in frame]
    volumes = [row["v"] for row in frame]
    peak = max(range(len(highs)), key=lambda index: highs[index])
    moon = highs[peak]
    poc, nodes = _profile(highs, lows, volumes)
    named = [
        ("POC", _first_above(current, [poc] + nodes)),
        ("Chiusura inefficienza", _gap_close(highs, lows, current)),
        ("Minimo pre-massimi", _prior_low(highs, lows, peak, current)),
        ("Massimi", moon if moon > current * 1.003 else 0),
    ]
    base = _prior_low(highs, lows, peak, 0) or min(lows)
    fib = _fib(base, moon)
    if current >= moon * 0.98:
        named.append(("Fib 1.272", fib["1272"]))
        named.append(("Fib 1.618", fib["1618"]))
    ordered = [(name, level) for name, level in named if level and level > current * 1.003]
    ordered.sort(key=lambda item: item[1])
    sizes = (30, 30, 25, 15, 0, 0)
    keys = ("t1", "t2", "t3", "moon", "fib", "fib2")
    slots = {"source": "structure", "fib_1272": fib["1272"], "fib_1618": fib["1618"], "highs": round(moon, 2)}
    for index, (name, level) in enumerate(ordered[:6]):
        slots[keys[index]] = _slot(level, entry, current, sizes[index], name)
    for key in ("t1", "t2", "t3"):
        slots.setdefault(key, {})
    return slots


def _bars(bars):
    rows = []
    for bar in bars or []:
        if not isinstance(bar, dict):
            continue
        high = _f(bar.get("h", bar.get("High")))
        low = _f(bar.get("l", bar.get("Low")))
        close = _f(bar.get("c", bar.get("Close")))
        volume = _f(bar.get("v", bar.get("Volume")))
        stamp = str(bar.get("date") or bar.get("datetime") or "")[:10]
        if high <= 0 or low <= 0 or close <= 0 or high < low:
            continue
        rows.append({"date": stamp, "h": high, "l": low, "c": close, "v": max(volume, 0.0)})
    return rows


def _weekly(rows):
    from datetime import date as date_cls
    buckets = []
    current = None
    for row in rows:
        key = None
        if len(row["date"]) == 10:
            year, month, day = (int(part) for part in row["date"].split("-"))
            key = date_cls(year, month, day).isocalendar()[:2]
        if current is None or current["key"] != key:
            if current:
                buckets.append(current)
            current = dict(row)
            current["key"] = key
        else:
            current["h"] = max(current["h"], row["h"])
            current["l"] = min(current["l"], row["l"])
            current["c"] = row["c"]
            current["v"] += row["v"]
    if current:
        buckets.append(current)
    return buckets


def _profile(highs, lows, volumes, bins=48):
    lo = min(lows)
    hi = max(highs)
    if hi <= lo:
        return 0.0, []
    width = (hi - lo) / bins
    hist = [0.0] * bins
    for high, low, volume in zip(highs, lows, volumes):
        if volume <= 0:
            continue
        start = min(bins - 1, max(0, int((low - lo) / width)))
        end = min(bins - 1, max(0, int((high - lo) / width)))
        share = volume / max(1, end - start + 1)
        for index in range(start, end + 1):
            hist[index] += share
    peak = max(range(bins), key=lambda index: hist[index])
    nodes = []
    for index in range(1, bins - 1):
        if hist[index] >= hist[peak] * 0.55 and hist[index] >= hist[index - 1] and hist[index] >= hist[index + 1]:
            nodes.append(round(lo + (index + 0.5) * width, 2))
    return round(lo + (peak + 0.5) * width, 2), nodes


def _first_above(price, levels):
    above = sorted(level for level in levels if level and level > price * 1.003)
    return above[0] if above else 0.0


def _gap_close(highs, lows, price):
    pending = []
    for index in range(2, len(highs)):
        if highs[index] < lows[index - 2]:
            top = lows[index - 2]
            if top <= price * 1.003:
                continue
            if any(highs[later] >= top for later in range(index + 1, len(highs))):
                continue
            pending.append(top)
    return round(min(pending), 2) if pending else 0.0


def _prior_low(highs, lows, peak, price):
    span = 3
    swings = []
    for index in range(span, max(span, peak)):
        window = lows[index - span:index + span + 1]
        if lows[index] <= min(window) and highs[peak] - lows[index] >= highs[peak] * 0.04:
            swings.append(lows[index])
    above = [level for level in swings if level > price * 1.003]
    if above:
        return round(above[-1], 2)
    if swings and swings[-1] > price * 1.003:
        return round(swings[-1], 2)
    return 0.0


def _fib(base, high):
    if high <= base:
        return {"1272": 0.0, "1618": 0.0}
    leg = high - base
    return {"1272": round(base + leg * 1.272, 2), "1618": round(base + leg * 1.618, 2)}


def _slot(level, entry, current, size, label):
    level = round(float(level), 2)
    span = level - entry
    progress = max(0.0, min(100.0, (current - entry) / span * 100)) if span > 0 else 0.0
    return {
        "price": level,
        "target_price": level,
        "pct": round((level / entry - 1) * 100, 2) if entry else 0,
        "size_pct": size,
        "progress": round(progress, 1),
        "reached": bool(current >= level),
        "distance_pct": round((level - current) / current * 100, 2) if current else 0,
        "label": label,
    }


