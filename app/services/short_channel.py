"""
Max Short — mirror of Max long for metals and indices.
Rounding top + failed spikes above POC + Siffredi bearish + retest.
Macro dump gate (5 ingredients) filters when shorts are allowed.
Disabled by default.
"""
from datetime import datetime

SHORT_METALS = ("GLD", "SLV")
SHORT_INDICES = ("QQQ", "IWM", "DIA", "RSP")
SHORT_UNIVERSE = SHORT_METALS + SHORT_INDICES
LIQUID_ETF = ("SPY", "QQQ", "GLD", "TLT", "IWM")


def _f(value, default=0.0):
    try:
        return float(value or default)
    except (TypeError, ValueError):
        return default


def macro_dump_score(market_ctx: dict, prices: dict) -> dict:
    """
    5 dump ingredients:
    1. Indices decline in chorus
    2. Liquid ETFs have POC above price
    3. Indices have spiked recently (missile)
    4. VIX volatile
    5. Oil pumps while equity drops
    """
    score = 0
    reasons = []

    # 1. Chorus decline
    indices = ["SPY", "QQQ", "IWM"]
    declines = 0
    for t in indices:
        info = prices.get(t) or {}
        chg = _f(info.get("change_5d"))
        ema20 = _f(info.get("ema20"))
        price = _f(info.get("price"))
        if chg < 0 and ema20 > 0 and price < ema20:
            declines += 1
    if declines >= 2:
        score += 1
        reasons.append("chorus_decline")

    # 2. POC above on liquid ETFs
    poc_above = 0
    for t in LIQUID_ETF:
        info = prices.get(t) or {}
        price = _f(info.get("price"))
        poc = _f(info.get("poc"))
        if price > 0 and poc > price:
            poc_above += 1
    if poc_above >= 3:
        score += 1
        reasons.append("poc_above")

    # 3. Missile (spiked then rolling)
    for t in ("SPY", "QQQ"):
        info = prices.get(t) or {}
        spike = _f(info.get("spike_20d"))
        if spike >= 8.0:
            score += 1
            reasons.append(f"missile_{t}")
            break

    # 4. VIX volatile
    vix = prices.get("VIX") or prices.get("VXX") or {}
    vix_level = _f(vix.get("price"))
    vix_range = _f(vix.get("range_5d_pct"))
    if vix_level > 20 or vix_range > 15:
        score += 1
        reasons.append("vix_volatile")

    # 5. Oil pump
    oil = prices.get("USO") or prices.get("CL") or {}
    oil_chg = _f(oil.get("change_10d"))
    spy_chg = _f((prices.get("SPY") or {}).get("change_5d"))
    if oil_chg >= 5.0 and spy_chg < 0:
        score += 1
        reasons.append("oil_pump")

    return {"score": score, "reasons": reasons, "max": 5}


def _excess_flags(info: dict) -> dict:
    """Ergocita-style excess: only 'way outside' counts."""
    price = _f(info.get("price"))
    ema200 = _f(info.get("ema200"))
    atr = _f(info.get("atr"))
    z = _f(info.get("z_score"))
    upside = False
    downside = False
    if ema200 > 0 and atr > 0:
        dist_atr = (price - ema200) / atr
        upside = dist_atr > 3.0 or z > 2.5
        downside = dist_atr < -3.0 or z < -2.5
    elif z:
        upside = z > 2.5
        downside = z < -2.5
    return {"excess_up": upside, "excess_down": downside, "z": z}


def _poisson_ok(info: dict) -> bool:
    """If price drops with volume spike, it's flow not excess — skip."""
    chg = _f(info.get("change_5d"))
    vol_ratio = _f(info.get("volume_ratio"), 1.0)
    if chg < -2.0 and vol_ratio > 1.5:
        return False
    return True



def compute_short_structure(bars, poc=0.0) -> dict:
    """Real short structure from daily bars. Retest is optional."""
    if not bars or len(bars) < 20:
        return {}
    recent = bars[-40:]

    def _bar(bar, *keys):
        for key in keys:
            if bar.get(key) not in (None, ""):
                return _f(bar.get(key))
        return 0.0

    highs = [_bar(b, "h", "high", "High") for b in recent]
    lows = [_bar(b, "l", "low", "Low") for b in recent]
    closes = [_bar(b, "c", "close", "Close") for b in recent]
    opens = [_bar(b, "o", "open", "Open") for b in recent]
    if min(highs[-20:] + lows[-20:] + closes[-20:]) <= 0:
        return {}

    high, low, close, open_ = highs[-1], lows[-1], closes[-1], opens[-1]
    span = high - low
    body_pct = abs(close - open_) / span if span > 0 else 0.0
    close_pos = (close - low) / span if span > 0 else 0.5
    high_20 = max(highs[-20:])
    low_20 = min(lows[-20:])

    failed = 0
    if poc > 0:
        for idx in range(-20, 0):
            if highs[idx] > poc and closes[idx] < poc:
                failed += 1

    # Retest: a recent bar tagged the POC and price pulled back. Bonus, not required.
    retest = False
    if poc > 0:
        for idx in range(-8, 0):
            if abs(highs[idx] - poc) / poc <= 0.012 and close < highs[idx]:
                retest = True
                break

    swings = []
    for idx in range(2, len(highs) - 2):
        if highs[idx] >= max(highs[idx - 2:idx]) and highs[idx] >= max(highs[idx + 1:idx + 3]):
            swings.append((idx, highs[idx]))
    head_shoulders = False
    if len(swings) >= 3:
        left, head, right = swings[-3], swings[-2], swings[-1]
        head_shoulders = (
            head[1] > left[1]
            and head[1] > right[1]
            and right[1] >= left[1] * 0.97
            and close < right[1]
        )

    pos = (close - low_20) / (high_20 - low_20) if high_20 > low_20 else 0.5
    rounding = pos > 0.7 and max(highs[-5:]) < high_20 * 0.995
    siffredi = body_pct > 0.6 and close_pos < 0.25 and close < open_

    return {
        "high_20": round(high_20, 4),
        "low_20": round(low_20, 4),
        "body_pct": round(body_pct, 3),
        "close_position": round(close_pos, 3),
        "failed_spikes_above_poc": failed,
        "retest_poc": retest,
        "head_and_shoulders": head_shoulders,
        "rounding_top": rounding,
        "siffredi_bearish": siffredi,
    }


def derive_short_features(info: dict) -> dict:
    """Short features from real bars. Retest is a condition, not a gate."""
    structure = compute_short_structure(info.get("bars") or [], _f(info.get("poc")))
    out = {
        "failed_spikes_above_poc": int(structure.get("failed_spikes_above_poc") or info.get("failed_spikes_above_poc") or 0),
        "rounding_top": bool(structure.get("rounding_top") or info.get("rounding_top")),
        "siffredi_bearish": bool(structure.get("siffredi_bearish") or info.get("siffredi_bearish")),
        "retest_poc": bool(structure.get("retest_poc") or info.get("retest_poc")),
        "head_and_shoulders": bool(structure.get("head_and_shoulders") or info.get("head_and_shoulders")),
        "poc_migration_up": bool(info.get("poc_migration_up")),
    }
    if structure:
        return out
    price = _f(info.get("price"))
    high_20 = _f(info.get("high_20"))
    low_20 = _f(info.get("low_20"))
    if high_20 > 0 and low_20 > 0 and price > 0:
        pos = (price - low_20) / (high_20 - low_20) if high_20 > low_20 else 0.5
        out["rounding_top"] = pos > 0.75
    return out

def build_short_candidates(market_ctx: dict, prices: dict, params: dict) -> list:
    if not params.get("short_enabled", False):
        return []

    dump = macro_dump_score(market_ctx, prices)
    regime = (market_ctx.get("market_regime") or "").upper()
    tape = market_ctx.get("futures_tape") or {}
    bias = float(tape.get("bias") or 0)
    reads = {item.get("name"): item for item in (tape.get("reads") or [])}
    leaders_down = all((reads.get(name) or {}).get("score", 0) < 0 for name in ("ES", "NQ") if name in reads)
    if bias <= -0.25:
        dump["score"] += 1
        dump["reasons"].append("tape_against")
    if leaders_down:
        dump["score"] += 1
        dump["reasons"].append("leaders_accept_below")
    min_dump = int(params.get("short_min_dump_score", 3))
    if bias >= 0.25:
        min_dump += 1
    force_bear = regime in ("BEAR", "CRASH") or leaders_down
    if dump["score"] < min_dump and not force_bear:
        return []

    max_notional = float(params.get("short_max_notional", 5000))
    candidates = []

    for ticker in SHORT_UNIVERSE:
        if ticker == "SPY":
            continue
        info = prices.get(ticker) or {}
        price = _f(info.get("price"))
        if price <= 0:
            continue
        if not _poisson_ok(info):
            continue

        excess = _excess_flags(info)
        poc = _f(info.get("poc"))
        vah = _f(info.get("vah"))
        ema20 = _f(info.get("ema20"))
        ema50 = _f(info.get("ema50"))
        ema200 = _f(info.get("ema200"))
        rsi = _f(info.get("rsi"), 50)
        feats = derive_short_features(info)
        failed_spikes = feats["failed_spikes_above_poc"]
        rounding = feats["rounding_top"]
        siffredi = feats["siffredi_bearish"]
        retest = feats["retest_poc"]
        head_shoulders = feats["head_and_shoulders"]
        poc_shift_up = feats["poc_migration_up"]

        # Retest is a bonus. Head and shoulders or a rejection candle can stand alone.
        score = 0
        if rounding:
            score += 20
        if failed_spikes >= 2:
            score += 15
        elif failed_spikes == 1:
            score += 8
        if head_shoulders:
            score += 25
        if siffredi:
            score += 25
        if retest:
            score += 10
        if poc_shift_up:
            score += 10
        if excess["excess_up"]:
            score += 10
        if ema200 > 0 and price < ema200:
            score += 5
        if dump["score"] >= 4:
            score += 5

        if score < 40:
            continue

        quality = "STRONG" if score >= 70 else "GOOD" if score >= 55 else "WEAK"

        # Metals more permissive in neutral if STRONG
        is_metal = ticker in SHORT_METALS
        if not is_metal and regime not in ("BEAR", "CRASH", "NEUTRAL") and quality != "STRONG":
            continue

        stop = round(max(vah, ema20 * 1.02 if ema20 else price * 1.05), 2)
        if stop <= price:
            stop = round(price * 1.04, 2)
        target = round(price * 0.92, 2)
        risk = stop - price
        reward = price - target
        rr = round(reward / risk, 2) if risk > 0 else 0
        if rr < 1.0:
            continue

        state = "RETEST" if retest else "TRIGGERED" if (siffredi or head_shoulders) else "ARMED" if failed_spikes >= 2 else "DETECTED"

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
            "setup_type": "max_short",
            "short_quality": quality,
            "short_score": score,
            "short_state": state,
            "dump_score": dump["score"],
            "dump_reasons": dump["reasons"],
            "excess_up": excess["excess_up"],
            "head_and_shoulders": head_shoulders,
            "retest_poc": retest,
            "confluence": min(95, score),
            "conditional": state in ("DETECTED", "ARMED"),
            "created_at": datetime.utcnow().isoformat(),
        })

    candidates.sort(key=lambda c: (c["short_score"], c["dump_score"]), reverse=True)
    slots = int(params.get("short_slots", 2))
    return candidates[:slots]
