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
    if channel in ("MAX", "ALPHA", "TREND", "SHORT", "LEAD"):
        return channel
    setup = str(buy.get("setup_type") or "").lower()
    if setup.startswith("max"):
        return "MAX"
    if setup.startswith("trend"):
        return "TREND"
    if setup == "leadership":
        return "LEAD"
    if "short" in setup:
        return "SHORT"
    agent = str(buy.get("agent") or "").lower()
    if "max" in agent:
        return "MAX"
    if "alpha" in agent:
        return "ALPHA"
    if setup == "adopted":
        return "ALPHA"
    if setup and setup not in ("unknown", "neutral", ""):
        return "ALPHA"
    # Pre-channel trades (luglio-settembre): un solo libro, Alpha.
    if not channel:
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


def _cluster(levels, pct=0.035):
    groups = []
    for level in sorted(level for level in levels if level and level > 0):
        if groups and (level - groups[-1][-1]) / level <= pct:
            groups[-1].append(level)
        else:
            groups.append([level])
    return [sum(group) / len(group) for group in groups]


def _long_swing_targets(highs, lows, volumes, price):
    """First target is the prior high you can see. The next one exists only if a
    real shelf or an old POC is in the way. ATH is always a target. One Fibonacci
    slice is left beyond ATH for new highs."""
    span = 4
    swings = []
    for index in range(span, len(highs) - span):
        if highs[index] >= max(highs[index - span:index + span + 1]) and highs[index] > price * 1.02:
            swings.append(highs[index])
    shelves = [level for level in _cluster(swings) if level > price * 1.02]
    ordered = []
    if shelves:
        ordered.append((round(shelves[0], 2), "Massimi precedenti"))
    poc, nodes = _profile(highs, lows, volumes)
    candidates = []
    for level in [poc] + list(nodes):
        if not level or level <= price * 1.04:
            continue
        if any(abs(level - have) / level < 0.03 for have, _label in ordered):
            continue
        label = "Vecchio POC" if poc and abs(level - poc) / max(poc, 0.01) < 0.012 else "Resistenza"
        candidates.append((level, label))
    if len(shelves) > 1 and all(abs(shelves[1] - have) / shelves[1] >= 0.03 for have, _label in ordered):
        candidates.append((shelves[1], "Massimi precedenti"))
    candidates.sort(key=lambda item: item[0])
    if candidates:
        level, label = candidates[0]
        ordered.append((round(level, 2), label))
    ath = max(highs) if highs else 0
    peak_index = highs.index(ath) if highs else 0
    leg_low = min(lows[peak_index:]) if lows and peak_index < len(lows) else (min(lows) if lows else 0)
    if ath > price * 1.03:
        if any(abs(ath - have) / ath <= 0.025 for have, _label in ordered):
            ordered = [
                (round(ath, 2) if abs(have - ath) / ath <= 0.025 else have,
                 "ATH" if abs(have - ath) / ath <= 0.025 else label)
                for have, label in ordered
            ]
        else:
            ordered.append((round(ath, 2), "ATH"))
    if ath > price and leg_low and ath > leg_low:
        extension = _fib_extensions(leg_low, ath, "long")["1272"]
        if extension > ath * 1.01:
            ordered.append((extension, "Fettina nuovi massimi"))
    return ordered[:4]


def structural_ladder(bars, price: float = 0, entry: float = 0, side: str = "long") -> dict:
    """
    Targets for this chart, at this price.
    Long: every volume node, open gap and swing above price, nearest first.
    Short, including metals: the same map below price.
    A POC can sit beyond a gap. Nothing is assigned a fixed slot.
    """
    rows = _bars(bars)
    current = price or (rows[-1]["c"] if rows else 0)
    entry = entry or current
    side = "short" if str(side).lower() == "short" else "long"
    if len(rows) < 30 or current <= 0:
        return {"source": "none", "t1": {}, "t2": {}, "t3": {}, "side": side}
    if side == "long":
        highs = [row["h"] for row in rows]
        lows = [row["l"] for row in rows]
        volumes = [row["v"] for row in rows]
        ordered = _long_swing_targets(highs, lows, volumes, current)
        sizes = {
            "Massimi precedenti": 40,
            "Vecchio POC": 30,
            "Resistenza": 30,
            "ATH": 20,
            "Fettina nuovi massimi": 10,
        }
        keys = ("t1", "t2", "t3", "moon")
        slots = {"source": "structure", "side": side, "highs": round(max(highs), 2) if highs else 0}
        for index, (level, label) in enumerate(ordered):
            slots[keys[index]] = _slot(level, entry, current, sizes.get(label, 20), label, side)
        for key in ("t1", "t2", "t3"):
            slots.setdefault(key, {})
        return slots
    weekly = _weekly(rows)
    frame = weekly if len(weekly) >= 26 else rows
    highs = [row["h"] for row in frame]
    lows = [row["l"] for row in frame]
    volumes = [row["v"] for row in frame]
    found = _chart_levels(highs, lows, volumes, current, side)
    ordered = _dedupe(found, side)
    # Un livello sotto il 4% è rumore daily, non un target weekly.
    ordered = [(level, label) for level, label in ordered if abs(level / current - 1) >= 0.04]
    sizes = (30, 30, 25, 15)
    keys = ("t1", "t2", "t3", "moon")
    extreme = max(highs) if side == "long" else min(lows)
    fib = _fib_extensions(min(lows), max(highs), side)
    slots = {
        "source": "weekly" if frame is weekly else "structure",
        "side": side,
        "fib_1272": fib["1272"],
        "fib_1618": fib["1618"],
        "highs": round(extreme, 2),
    }
    for index, (level, label) in enumerate(ordered[:3]):
        slots[keys[index]] = _slot(level, entry, current, sizes[index], label, side)
    ath = max(highs) if side == "long" else min(lows)
    t3_price = (slots.get("t3") or {}).get("price") or 0
    if side == "long" and ath > entry and ath > t3_price:
        slots["moon"] = _slot(ath, entry, current, 15, "ATH", side)
    elif side == "short" and ath < entry and (not t3_price or ath < t3_price):
        slots["moon"] = _slot(ath, entry, current, 15, "ATH", side)
    for key in ("t1", "t2", "t3"):
        slots.setdefault(key, {})
    return slots


def _chart_levels(highs, lows, volumes, price, side):
    poc, nodes = _profile(highs, lows, volumes)
    found = []
    for level in [poc] + nodes:
        if _on_side(level, price, side):
            found.append((level, "POC" if abs(level - poc) < 0.01 else "Nodo volume"))
    found.extend(_gaps(highs, lows, price, side))
    found.extend(_swings(highs, lows, price, side))
    if side == "long":
        extreme = max(highs)
        if extreme > price * 1.003:
            found.append((extreme, "Massimi"))
        if price >= extreme * 0.98:
            fib = _fib_extensions(min(lows), extreme, side)
            found.append((fib["1272"], "Fib 1.272"))
            found.append((fib["1618"], "Fib 1.618"))
    else:
        extreme = min(lows)
        if extreme < price * 0.997:
            found.append((extreme, "Minimi"))
        if price <= extreme * 1.02:
            fib = _fib_extensions(max(highs), extreme, side)
            found.append((fib["1272"], "Fib 1.272"))
            found.append((fib["1618"], "Fib 1.618"))
    return [(level, label) for level, label in found if level and level > 0]


def _on_side(level, price, side):
    if not level or price <= 0:
        return False
    if side == "short":
        return level < price * 0.997
    return level > price * 1.003


def _gaps(highs, lows, price, side):
    found = []
    for index in range(2, len(highs)):
        if side == "long" and highs[index] < lows[index - 2]:
            top = lows[index - 2]
            bottom = highs[index]
            if any(highs[later] >= top for later in range(index + 1, len(highs))):
                continue
            if _on_side(top, price, side):
                found.append((top, "Chiusura inefficienza"))
            if _on_side(bottom, price, side):
                found.append((bottom, "Inefficienza"))
        elif side == "short" and lows[index] > highs[index - 2]:
            bottom = highs[index - 2]
            top = lows[index]
            if any(lows[later] <= bottom for later in range(index + 1, len(lows))):
                continue
            if _on_side(bottom, price, side):
                found.append((bottom, "Chiusura inefficienza"))
            if _on_side(top, price, side):
                found.append((top, "Inefficienza"))
    return found


def _swings(highs, lows, price, side):
    span = 3
    found = []
    for index in range(span, len(highs) - span):
        if highs[index] >= max(highs[index - span:index + span + 1]) and _on_side(highs[index], price, side):
            found.append((highs[index], "Massimo precedente"))
        if lows[index] <= min(lows[index - span:index + span + 1]) and _on_side(lows[index], price, side):
            found.append((lows[index], "Minimo precedente"))
    return found


def _dedupe(found, side):
    rank = {
        "POC": 6, "Nodo volume": 5, "Chiusura inefficienza": 5, "Inefficienza": 4,
        "Minimo precedente": 3, "Massimo precedente": 3, "Massimi": 2, "Minimi": 2,
        "Fib 1.272": 1, "Fib 1.618": 1,
    }
    ordered = sorted(found, key=lambda item: item[0], reverse=(side == "short"))
    kept = []
    for level, label in ordered:
        if kept and abs(level - kept[-1][0]) / level <= 0.015:
            if rank.get(label, 0) > rank.get(kept[-1][1], 0):
                kept[-1] = (level, label)
            continue
        kept.append((round(level, 2), label))
    return kept


def _fib_extensions(base, extreme, side):
    if extreme == base:
        return {"1272": 0.0, "1618": 0.0}
    leg = abs(extreme - base)
    if side == "short":
        return {"1272": round(extreme - leg * 0.272, 2), "1618": round(extreme - leg * 0.618, 2)}
    return {"1272": round(extreme + leg * 0.272, 2), "1618": round(extreme + leg * 0.618, 2)}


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
        if hist[index] >= hist[peak] * 0.40 and hist[index] >= hist[index - 1] and hist[index] >= hist[index + 1]:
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


def _slot(level, entry, current, size, label, side="long"):
    level = round(float(level), 2)
    if side == "short":
        span = entry - level
        progress = max(0.0, min(100.0, (entry - current) / span * 100)) if span > 0 else 0.0
        reached = bool(current <= level)
        distance = round((current - level) / current * 100, 2) if current else 0
    else:
        span = level - entry
        progress = max(0.0, min(100.0, (current - entry) / span * 100)) if span > 0 else 0.0
        reached = bool(current >= level)
        distance = round((level - current) / current * 100, 2) if current else 0
    return {
        "price": level,
        "target_price": level,
        "pct": round((level / entry - 1) * 100, 2) if entry else 0,
        "size_pct": size,
        "progress": round(progress, 1),
        "reached": reached,
        "distance_pct": distance,
        "label": label,
    }


