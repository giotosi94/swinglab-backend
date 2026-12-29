import threading
import math
import numpy as np
import pandas as pd


def _native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_native(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_native(item) for item in value)
    return value


def _safe_float(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _atr_series(df, period=14):
    previous = df["Close"].shift(1)
    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous).abs(),
        (df["Low"] - previous).abs(),
    ], axis=1).max(axis=1)
    return true_range.rolling(period, min_periods=period).mean()


def _volume_profile(df, bins=48):
    if df is None or len(df) < 8:
        return None
    window = df.reset_index(drop=True)
    low = _safe_float(window["Low"].min())
    high = _safe_float(window["High"].max())
    if high <= low:
        return None
    edges = np.linspace(low, high, bins + 1)
    volumes = np.zeros(bins, dtype=float)
    lows = np.nan_to_num(window["Low"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    highs = np.nan_to_num(window["High"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    raw_volumes = np.maximum(np.nan_to_num(window["Volume"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    valid = (highs >= lows) & (raw_volumes > 0)
    starts = np.clip(np.searchsorted(edges, lows, side="right") - 1, 0, bins - 1)
    ends = np.clip(np.searchsorted(edges, highs, side="left"), 0, bins - 1)
    for start, end, bar_volume in zip(starts[valid], ends[valid], raw_volumes[valid]):
        volumes[start:end + 1] += bar_volume / max(1, end - start + 1)
    total = float(volumes.sum())
    if total <= 0:
        return None
    centers = (edges[:-1] + edges[1:]) / 2
    poc_index = int(np.argmax(volumes))
    ranked = np.argsort(volumes)[::-1]
    selected = []
    cumulative = 0.0
    for index in ranked:
        selected.append(int(index))
        cumulative += float(volumes[index])
        if cumulative >= total * 0.70:
            break
    return {
        "poc": round(float(centers[poc_index]), 2),
        "vah": round(float(centers[max(selected)]), 2),
        "val": round(float(centers[min(selected)]), 2),
        "concentration_pct": round(float(volumes[poc_index] / total * 100), 2),
        "bars": len(window),
        "window_start": window["datetime"].iloc[0].strftime("%Y-%m-%d"),
        "window_end": window["datetime"].iloc[-1].strftime("%Y-%m-%d"),
    }


def _rolling_profile(df, lookback, shift=5):
    current = _volume_profile(df.tail(lookback), bins=48)
    previous = _volume_profile(df.iloc[:-shift].tail(lookback), bins=48) if len(df) >= lookback + shift else None
    if not current:
        return None
    migration = 0.0
    if previous and previous.get("poc", 0) > 0:
        migration = (current["poc"] - previous["poc"]) / previous["poc"] * 100
    current["lookback"] = lookback
    current["migration_5d_pct"] = round(migration, 2)
    current["migration"] = "UP" if migration >= 0.75 else "DOWN" if migration <= -0.75 else "STABLE"
    return current


def _swing_points(values, left=3, right=3, mode="low"):
    points = []
    for index in range(left, len(values) - right):
        section = values[index - left:index + right + 1]
        if mode == "low" and values[index] == np.min(section):
            points.append(index)
        if mode == "high" and values[index] == np.max(section):
            points.append(index)
    return points


def _data_quality(df, as_of=None):
    anomalies = []
    duplicate_count = int(df["datetime"].duplicated().sum())
    clean = df.copy().sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)
    invalid_ohlc = clean[
        (clean["Low"] <= 0)
        | (clean["High"] < clean["Low"])
        | (clean["Open"] < clean["Low"])
        | (clean["Open"] > clean["High"])
        | (clean["Close"] < clean["Low"])
        | (clean["Close"] > clean["High"])
        | (clean["Volume"] < 0)
    ]
    if len(invalid_ohlc):
        anomalies.append({"type": "INVALID_OHLC", "count": len(invalid_ohlc)})
    returns = clean["Close"].pct_change()
    jumps = returns[returns.abs() >= 0.35]
    split_suspects = []
    for index, change in jumps.items():
        if index <= 0:
            continue
        ratio = clean["Close"].iloc[index] / clean["Close"].iloc[index - 1]
        common_split = min(abs(ratio - level) for level in (0.1, 0.2, 0.25, 0.3333, 0.5, 2.0, 3.0, 4.0, 5.0, 10.0))
        if common_split <= 0.08 or abs(change) >= 0.60:
            split_suspects.append({
                "date": clean["datetime"].iloc[index].strftime("%Y-%m-%d"),
                "change_pct": round(change * 100, 2),
                "ratio": round(ratio, 4),
            })
    if split_suspects:
        anomalies.append({"type": "CORPORATE_ACTION_OR_SCALE_BREAK", "events": split_suspects[-5:]})
    if duplicate_count:
        anomalies.append({"type": "DUPLICATE_DATES", "count": duplicate_count})
    last_bar = pd.Timestamp(clean["datetime"].iloc[-1]) if len(clean) else None
    if last_bar is not None:
        if last_bar.tzinfo is not None:
            last_bar = last_bar.tz_convert(None)
        if as_of is not None:
            today = pd.Timestamp(as_of)
            if today.tzinfo is not None:
                today = today.tz_convert(None)
            today = today.normalize()
        else:
            today = pd.Timestamp.utcnow().tz_localize(None).normalize()
        last_bar_day = last_bar.normalize()
        stale_days = max(0, int((today - last_bar_day).days))
    else:
        stale_days = 9999
    if stale_days > 7:
        anomalies.append({
            "type": "STALE_OR_DELISTED",
            "last_bar_date": last_bar.strftime("%Y-%m-%d") if last_bar is not None else None,
            "stale_days": stale_days,
        })
    has_corporate_action = bool(split_suspects)
    is_stale = stale_days > 7
    status = "FAILED" if invalid_ohlc.shape[0] > 0 or has_corporate_action or is_stale else "OK"
    return {
        "status": status,
        "live_eligible": status == "OK",
        "bars": len(clean),
        "duplicate_dates": duplicate_count,
        "last_bar_date": last_bar.strftime("%Y-%m-%d") if last_bar is not None else None,
        "stale_days": stale_days,
        "is_stale": is_stale,
        "corporate_action_suspected": has_corporate_action,
        "anomalies": anomalies,
    }


DEFAULT_CYCLE_GATES = {
    "min_years": 5.0,
    "upper_position_pct": 60.0,
    "upper_prior_advance_pct": 100.0,
    "deep_position_pct": 40.0,
    "deep_decline_pct": -40.0,
    "apply_upper_block": True,
    "allow_rounding_exemption": True,
    "min_headroom_atr": 0.0,
}
LIVE_MAX_POLICY = "max_cycle_paper_v1"
LIVE_CYCLE_GATES = {
    **DEFAULT_CYCLE_GATES,
    # Block only when price is already near the highs, not for sitting in the middle of the range.
    "near_high_pct": 15.0,
    "apply_upper_block": True,
    "allow_rounding_exemption": False,
    "min_headroom_atr": 0.0,
}


def live_cycle_blocked(cycle):
    return _cycle_gates(cycle, None, LIVE_CYCLE_GATES)["upper_extended"]


EXEMPTION_STATES = ("ROUNDING_NECK_BREAKOUT", "POC_NECK_RETEST_CONFIRMED", "SECOND_LEG_REENTRY")


def _overhead_headroom(price, atr, profiles, structural_profiles):
    if price <= 0 or atr <= 0:
        return None, None
    levels = []
    for profile in structural_profiles or []:
        for key in ("poc", "vah"):
            level = _safe_float(profile.get(key))
            if level > price + atr * 0.25:
                levels.append(level)
    for name in ("poc60", "poc120"):
        profile = (profiles or {}).get(name) or {}
        for key in ("poc", "vah"):
            level = _safe_float(profile.get(key))
            if level > price + atr * 0.25:
                levels.append(level)
    if not levels:
        return None, None
    nearest = min(levels)
    return round(nearest, 4), round((nearest - price) / atr, 2)


def _cycle_gates(cycle, structural_base, settings):
    usable = bool(cycle and _safe_float(cycle.get("years")) >= settings["min_years"])
    position = _safe_float((cycle or {}).get("position_pct"), 50.0)
    prior_advance = _safe_float((cycle or {}).get("prior_advance_pct"), 0.0)
    decline = _safe_float((cycle or {}).get("decline_high_to_low_pct"), 0.0)
    from_high = _safe_float((cycle or {}).get("drawdown_from_high_pct"), -100.0)
    near_high = _safe_float(settings.get("near_high_pct"))
    if near_high > 0:
        upper_extended = bool(usable and from_high >= -near_high)
    else:
        upper_extended = bool(
            usable
            and position > settings["upper_position_pct"]
            and prior_advance >= settings["upper_prior_advance_pct"]
        )
    deep_base = bool(
        usable
        and position <= settings["deep_position_pct"]
        and decline <= settings["deep_decline_pct"]
    )
    rounding_breakout = bool(structural_base and structural_base.get("state") in EXEMPTION_STATES)
    return {
        "usable": usable,
        "years": _safe_float((cycle or {}).get("years")),
        "position_pct": position if usable else None,
        "zone": (cycle or {}).get("zone") if usable else None,
        "prior_advance_pct": prior_advance if usable else None,
        "decline_high_to_low_pct": decline if usable else None,
        "upper_extended": upper_extended,
        "deep_cycle_base": deep_base,
        "rounding_exemption_eligible": bool(deep_base and rounding_breakout),
    }


_WEEKLY_CACHE = threading.local()


def _weekly_frame(df):
    key = None
    if len(df):
        key = (
            len(df),
            df["datetime"].iloc[0],
            df["datetime"].iloc[-1],
            float(df["Close"].iloc[-1]),
            float(df["Close"].sum()),
            float(df["Volume"].sum()),
        )
        if getattr(_WEEKLY_CACHE, "key", None) == key:
            return _WEEKLY_CACHE.frame.copy()
    frame = df.set_index("datetime").resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna().reset_index()
    if key is not None:
        _WEEKLY_CACHE.key = key
        _WEEKLY_CACHE.frame = frame
        return frame.copy()
    return frame


def _structural_profiles(df, atr):
    weekly = _weekly_frame(df.tail(min(1000, len(df))))
    if len(weekly) < 30:
        return []
    lows = weekly["Low"].to_numpy(dtype=float)
    highs = weekly["High"].to_numpy(dtype=float)
    swing_lows = _swing_points(lows, 2, 2, "low")
    swing_highs = _swing_points(highs, 2, 2, "high")
    candidates = []
    for start in swing_lows:
        ends = [index for index in swing_highs if index >= start + 4]
        if not ends:
            continue
        end = max(ends, key=lambda index: highs[index])
        move = (highs[end] - lows[start]) / lows[start] * 100 if lows[start] > 0 else 0
        if move >= 15 and end - start >= 4:
            candidates.append((end, move, start, end))
    candidates = sorted(candidates, key=lambda item: (item[0], item[1]), reverse=True)
    profiles = []
    used = set()
    for _, move, start, end in candidates:
        key = (start, end)
        if key in used:
            continue
        used.add(key)
        start_date = weekly["datetime"].iloc[start]
        end_date = weekly["datetime"].iloc[end]
        segment = df[(df["datetime"] >= start_date) & (df["datetime"] <= end_date)]
        profile = _volume_profile(segment, bins=64)
        if not profile:
            continue
        poc = profile["poc"]
        zone = max(atr * 0.25, poc * 0.003)
        after = df[df["datetime"] > end_date]
        touches = []
        inside_previous = False
        for row in after.itertuples(index=False):
            inside = _safe_float(row.Low) <= poc + zone and _safe_float(row.High) >= poc - zone
            if inside and not inside_previous:
                touches.append(row.datetime.strftime("%Y-%m-%d"))
            inside_previous = inside
        close = _safe_float(df["Close"].iloc[-1])
        distance_atr = abs(close - poc) / atr if atr > 0 else 99.0
        if close < poc - zone:
            status = "BROKEN"
        elif touches and close > poc + zone:
            status = "RECLAIMED"
        elif len(touches) == 0:
            status = "VIRGIN"
        elif len(touches) == 1:
            status = "FIRST_TEST"
        else:
            status = "MULTI_TESTED"
        profile.update({
            "id": f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}",
            "type": "WEEKLY_IMPULSE",
            "impulse_start": start_date.strftime("%Y-%m-%d"),
            "impulse_end": end_date.strftime("%Y-%m-%d"),
            "impulse_move_pct": round(move, 2),
            "zone_low": round(poc - zone, 2),
            "zone_high": round(poc + zone, 2),
            "touch_count": len(touches),
            "first_test_date": touches[0] if touches else None,
            "last_test_date": touches[-1] if touches else None,
            "status": status,
            "distance_atr": round(distance_atr, 2),
            "actionable": distance_atr <= 1.0 and status in ("VIRGIN", "FIRST_TEST", "RECLAIMED"),
        })
        profiles.append(profile)
        if len(profiles) == 3:
            break
    return profiles


def _detect_active_base(df, atr):
    if len(df) < 60 or atr <= 0:
        return None
    best = None
    for length in (20, 30, 40, 60, 90):
        if len(df) < length + 20:
            continue
        window = df.tail(length).reset_index(drop=True)
        lows = window["Low"].to_numpy(dtype=float)
        highs = window["High"].to_numpy(dtype=float)
        swing_lows = _swing_points(lows, 2, 2, "low")
        swing_highs = _swing_points(highs, 2, 2, "high")
        if len(swing_lows) < 2 or len(swing_highs) < 2:
            continue
        high_prices = np.array([highs[index] for index in swing_highs[-5:]], dtype=float)
        tolerance = max(atr * 0.5, float(np.median(high_prices)) * 0.0075)
        clusters = []
        for value in sorted(high_prices):
            matched = False
            for cluster in clusters:
                if abs(value - np.median(cluster)) <= tolerance:
                    cluster.append(float(value))
                    matched = True
                    break
            if not matched:
                clusters.append([float(value)])
        tested = [cluster for cluster in clusters if len(cluster) >= 2]
        if not tested:
            continue
        base_low = float(np.min(lows))
        base_high = float(np.max(highs))
        width_pct = (base_high - base_low) / base_low * 100 if base_low > 0 else 999
        profile = _volume_profile(window, bins=48)
        if not profile:
            continue
        base_midpoint = base_low + (base_high - base_low) * 0.50
        qualified = [
            cluster for cluster in tested
            if float(np.median(cluster)) > profile["poc"]
            and float(np.median(cluster)) >= base_midpoint
        ]
        if not qualified:
            continue
        neck_cluster = max(qualified, key=lambda cluster: (float(np.median(cluster)), len(cluster)))
        neck = float(np.median(neck_cluster))
        low_sequence = [lows[index] for index in swing_lows[-4:]]
        higher_lows = bool(len(low_sequence) >= 2 and low_sequence[-1] >= low_sequence[0] * 0.98)
        current = float(window["Close"].iloc[-1])
        previous = float(window["Close"].iloc[-2])
        neck_low = neck - tolerance * 0.5
        neck_high = neck + tolerance * 0.5
        breakout_index = None
        for index in range(max(1, len(window) - 15), len(window)):
            if window["Close"].iloc[index] > neck_high + atr * 0.20 and window["Close"].iloc[index - 1] <= neck_high:
                breakout_index = index
                break
        breakout = breakout_index is not None
        breakout_date = window["datetime"].iloc[breakout_index].strftime("%Y-%m-%d") if breakout else None
        breakout_age_days = len(window) - 1 - breakout_index if breakout else None
        retest = False
        retest_index = None
        if breakout and breakout_index < len(window) - 1:
            post = window.iloc[breakout_index + 1:]
            mask = (post["Low"] <= neck_high + atr * 0.25) & (post["Close"] >= neck_low - atr * 0.25)
            if bool(mask.any()):
                retest = True
                retest_index = int(mask[mask].index[0])
        retest_date = window["datetime"].iloc[retest_index].strftime("%Y-%m-%d") if retest_index is not None else None
        retest_age_days = len(window) - 1 - retest_index if retest_index is not None else None
        breakout_fresh = breakout and breakout_age_days is not None and breakout_age_days <= 12
        retest_fresh = retest and retest_age_days is not None and retest_age_days <= 8
        if current < base_low - atr * 0.25:
            state = "BASE_INVALIDATED"
        elif breakout and retest and retest_fresh:
            state = "NECK_RETEST"
        elif breakout and breakout_fresh:
            state = "NECK_BREAKOUT"
        elif breakout:
            state = "POST_BREAKOUT"
        elif abs(current - neck) <= atr * 0.6:
            state = "NECK_TEST"
        else:
            state = "ACCUMULATION_BASE"
        quality = 0
        quality += 25 if higher_lows else 0
        quality += 20 if len(neck_cluster) >= 3 else 10
        quality += 20 if profile["poc"] >= base_low + (base_high - base_low) * 0.35 else 0
        volume_recent = _safe_float(window["Volume"].tail(10).mean())
        volume_old = _safe_float(window["Volume"].iloc[:10].mean())
        volume_contracting = volume_old > 0 and volume_recent <= volume_old * 0.90
        quality += 20 if volume_contracting else 0
        quality += 15 if width_pct <= 25 else 5 if width_pct <= 40 else 0
        result = {
            "state": state,
            "start": window["datetime"].iloc[0].strftime("%Y-%m-%d"),
            "days": length,
            "base_low": round(base_low, 2),
            "base_high": round(base_high, 2),
            "base_width_pct": round(width_pct, 2),
            "base_poc": profile["poc"],
            "base_vah": profile["vah"],
            "base_val": profile["val"],
            "neck_center": round(neck, 2),
            "neck_low": round(neck_low, 2),
            "neck_high": round(neck_high, 2),
            "neck_tests": len(neck_cluster),
            "higher_lows": higher_lows,
            "volume_contracting": volume_contracting,
            "quality_score": min(100, quality),
            "breakout": breakout,
            "breakout_date": breakout_date,
            "breakout_age_days": breakout_age_days,
            "breakout_fresh": breakout_fresh,
            "retest": retest,
            "retest_date": retest_date,
            "retest_age_days": retest_age_days,
            "retest_fresh": retest_fresh,
            "invalidation_price": round(base_low - atr * 0.25, 2),
        }
        if best is None or result["quality_score"] > best["quality_score"]:
            best = result
    return best


def _detect_weekly_rounding_base_v131(df, daily_atr):
    weekly = _weekly_frame(df.tail(min(1000, len(df))))
    if len(weekly) < 30:
        return None
    weekly_atr_series = _atr_series(weekly, 14)
    weekly_atr = _safe_float(weekly_atr_series.iloc[-1], daily_atr * 2.2)
    current_price = _safe_float(weekly["Close"].iloc[-1])
    best = None
    for length in (20, 26, 32, 40, 52, 65):
        if len(weekly) < length + 8:
            continue
        window = weekly.tail(length).reset_index(drop=True)
        preceding = weekly.iloc[max(0, len(weekly) - length - 26):len(weekly) - length].reset_index(drop=True)
        lows = window["Low"].to_numpy(dtype=float)
        highs = window["High"].to_numpy(dtype=float)
        closes = window["Close"].to_numpy(dtype=float)
        swing_lows = _swing_points(lows, 2, 2, "low")
        swing_highs = _swing_points(highs, 2, 2, "high")
        if len(swing_lows) < 2 or len(swing_highs) < 2:
            continue
        base_low = float(np.min(lows))
        bottom_index = int(np.argmin(lows))
        if bottom_index < 3 or bottom_index > len(window) - 4:
            continue
        prior_peak = float(preceding["High"].max()) if len(preceding) else float(np.max(highs[:bottom_index + 1]))
        markdown_pct = (base_low - prior_peak) / prior_peak * 100 if prior_peak > 0 else 0
        preceding_downtrend = False
        if len(preceding) >= 8:
            first_half = float(preceding["Close"].iloc[:max(3, len(preceding)//2)].mean())
            second_half = float(preceding["Close"].iloc[-max(3, len(preceding)//2):].mean())
            preceding_downtrend = second_half <= first_half * 0.92
        if markdown_pct > -15 and not preceding_downtrend:
            continue
        left_low_indices = [index for index in swing_lows if index <= bottom_index]
        right_low_indices = [index for index in swing_lows if index > bottom_index]
        if not right_low_indices:
            continue
        right_lows = [float(lows[index]) for index in right_low_indices[-4:]]
        right_side_recovery = right_lows[-1] >= base_low * 1.02
        double_bottom = any(abs(value - base_low) <= weekly_atr * 0.75 for value in right_lows)
        higher_second_low = any(value > base_low and value <= base_low + weekly_atr * 1.5 for value in right_lows)
        shape_valid = right_side_recovery and (double_bottom or higher_second_low)
        if not shape_valid:
            continue
        profile = _volume_profile(window, bins=56)
        if not profile:
            continue
        pre_bottom_highs = [index for index in swing_highs if index < bottom_index]
        post_bottom_highs = [index for index in swing_highs if index > bottom_index]
        structural_high_indices = pre_bottom_highs[-3:] + post_bottom_highs[-6:]
        if len(structural_high_indices) < 2:
            continue
        high_prices = np.array([highs[index] for index in structural_high_indices], dtype=float)
        tolerance = max(weekly_atr * 0.40, float(np.median(high_prices)) * 0.012)
        clusters = []
        for value in sorted(high_prices):
            matched = False
            for cluster in clusters:
                if abs(value - np.median(cluster)) <= tolerance:
                    cluster.append(float(value))
                    matched = True
                    break
            if not matched:
                clusters.append([float(value)])
        tested = [cluster for cluster in clusters if len(cluster) >= 2]
        if not tested:
            continue
        qualified = [cluster for cluster in tested if float(np.median(cluster)) >= profile["poc"] - weekly_atr * 0.25]
        if not qualified:
            continue
        neck_cluster = max(qualified, key=lambda cluster: (len(cluster), float(np.median(cluster))))
        neck = float(np.median(neck_cluster))
        neck_low = neck - tolerance * 0.5
        neck_high = neck + tolerance * 0.5
        poc_neck_distance_atr = abs(neck - profile["poc"]) / weekly_atr if weekly_atr > 0 else 99.0
        poc_neck_confluence = "STRONG" if poc_neck_distance_atr <= 0.50 else "NORMAL" if poc_neck_distance_atr <= 1.0 else "SEPARATE"
        breakout_indices = [
            index for index in range(max(1, bottom_index + 1), len(window))
            if closes[index] > neck_high + weekly_atr * 0.10 and closes[index - 1] <= neck_high
        ]
        breakout_index = breakout_indices[0] if breakout_indices else None
        breakout = breakout_index is not None
        breakout_age_weeks = len(window) - 1 - breakout_index if breakout else None
        breakout_recent = breakout and breakout_age_weeks <= 16
        post_breakout_high = float(np.max(highs[breakout_index:])) if breakout else 0.0
        post_breakout_high_index = int(breakout_index + np.argmax(highs[breakout_index:])) if breakout else None
        correction_origin = None
        inefficiency_type = None
        if breakout:
            search_start = max(0, bottom_index - 20)
            for index in range(search_start + 2, bottom_index + 1):
                if window["High"].iloc[index] < window["Low"].iloc[index - 2]:
                    level = float(window["Low"].iloc[index - 2])
                    if level > neck:
                        correction_origin = level if correction_origin is None else min(correction_origin, level)
                        inefficiency_type = "BEARISH_FVG_ORIGIN"
            if correction_origin is None:
                overhead = [float(highs[index]) for index in pre_bottom_highs if highs[index] > neck]
                correction_origin = min(overhead) if overhead else None
                inefficiency_type = "PRIOR_SWING_HIGH" if correction_origin else None
        target_reached = bool(correction_origin and post_breakout_high >= correction_origin - weekly_atr * 0.20)
        target_rejected = bool(target_reached and current_price <= correction_origin - weekly_atr * 0.50)
        return_after_target = bool(target_reached and post_breakout_high_index is not None and len(window) - 1 > post_breakout_high_index)
        near_neck = abs(current_price - neck) <= weekly_atr * 0.75
        retest_in_progress = bool(breakout and return_after_target and near_neck and current_price >= neck_low - weekly_atr * 0.30)
        recent = window.tail(5).reset_index(drop=True)
        recent_low_index = int(np.argmin(recent["Low"].to_numpy(dtype=float)))
        reaction_low_confirmed = recent_low_index <= 2 and recent_low_index < len(recent) - 1
        post_low_high = float(recent["High"].iloc[recent_low_index + 1:].max()) if recent_low_index < len(recent) - 1 else 0.0
        reaction_break = reaction_low_confirmed and float(recent["Close"].iloc[-1]) > post_low_high * 0.995
        selling_volume = _safe_float(recent.loc[recent["Close"] < recent["Open"], "Volume"].mean())
        prior_selling_volume = _safe_float(window.iloc[-10:-5].loc[window.iloc[-10:-5]["Close"] < window.iloc[-10:-5]["Open"], "Volume"].mean())
        selling_volume_contracting = prior_selling_volume <= 0 or selling_volume <= prior_selling_volume
        retest_confirmed = bool(retest_in_progress and reaction_low_confirmed and reaction_break and selling_volume_contracting and current_price >= neck_low)
        second_leg_ready = bool(retest_confirmed and target_rejected)
        failed_breakout = bool(breakout_recent and current_price < neck_low - weekly_atr * 0.35)
        quality = 0
        quality += 20 if markdown_pct <= -20 else 12
        quality += 20 if shape_valid else 0
        quality += 15 if len(neck_cluster) >= 3 else 10
        quality += 20 if poc_neck_confluence == "STRONG" else 12 if poc_neck_confluence == "NORMAL" else 0
        quality += 15 if right_side_recovery else 0
        quality += 10 if breakout else 0
        if not breakout and quality < 65:
            continue
        if failed_breakout:
            state = "FAILED_ROUNDING_BREAKOUT"
        elif second_leg_ready:
            state = "SECOND_LEG_REENTRY"
        elif retest_confirmed:
            state = "POC_NECK_RETEST_CONFIRMED"
        elif retest_in_progress:
            state = "POC_NECK_RETEST_IN_PROGRESS"
        elif target_rejected:
            state = "CORRECTION_ORIGIN_REJECTION"
        elif target_reached:
            state = "CORRECTION_ORIGIN_REACHED"
        elif breakout_recent:
            state = "ROUNDING_NECK_BREAKOUT"
        elif breakout:
            state = "HISTORICAL_ROUNDING_BREAKOUT"
        else:
            state = "ROUNDING_ACCUMULATION"
        next_required_event = None
        if state == "POC_NECK_RETEST_IN_PROGRESS":
            next_required_event = "REACTION_SWING"
        elif state == "ROUNDING_ACCUMULATION":
            next_required_event = "NECK_BREAKOUT"
        elif state == "CORRECTION_ORIGIN_REJECTION":
            next_required_event = "POC_NECK_RETEST"
        result = {
            "type": "ROUNDING_ACCUMULATION",
            "state": state,
            "start": window["datetime"].iloc[0].strftime("%Y-%m-%d"),
            "weeks": length,
            "base_low": round(base_low, 2),
            "base_poc": profile["poc"],
            "base_vah": profile["vah"],
            "base_val": profile["val"],
            "neck_center": round(neck, 2),
            "neck_low": round(neck_low, 2),
            "neck_high": round(neck_high, 2),
            "neck_tests": len(neck_cluster),
            "poc_neck_distance_atr": round(poc_neck_distance_atr, 2),
            "poc_neck_confluence": poc_neck_confluence,
            "markdown_pct": round(markdown_pct, 2),
            "shape_valid": shape_valid,
            "right_side_recovery": right_side_recovery,
            "quality_score": min(100, quality),
            "breakout": breakout,
            "breakout_date": window["datetime"].iloc[breakout_index].strftime("%Y-%m-%d") if breakout else None,
            "breakout_age_weeks": breakout_age_weeks,
            "breakout_recent": breakout_recent,
            "post_breakout_high": round(post_breakout_high, 2) if breakout else None,
            "correction_origin": round(correction_origin, 2) if correction_origin else None,
            "correction_origin_type": inefficiency_type,
            "target_reached": target_reached,
            "target_rejected": target_rejected,
            "retest_in_progress": retest_in_progress,
            "reaction_low_confirmed": reaction_low_confirmed,
            "reaction_break": reaction_break,
            "selling_volume_contracting": selling_volume_contracting,
            "retest_confirmed": retest_confirmed,
            "second_leg_ready": second_leg_ready,
            "failed_breakout": failed_breakout,
            "next_required_event": next_required_event,
            "invalidation_price": round(neck_low - weekly_atr * 0.35, 2),
        }
        if best is None or result["quality_score"] > best["quality_score"]:
            best = result
    return best

def _compression(df, atr_series, poc60):
    price = _safe_float(df["Close"].iloc[-1])
    atr20 = _safe_float(atr_series.tail(20).mean())
    atr60 = _safe_float(atr_series.tail(60).mean())
    range10 = (_safe_float(df["High"].tail(10).max()) - _safe_float(df["Low"].tail(10).min())) / price * 100 if price > 0 else 0
    range60 = (_safe_float(df["High"].tail(60).max()) - _safe_float(df["Low"].tail(60).min())) / price * 100 if price > 0 else 0
    mean20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std(ddof=0)
    bandwidth = _safe_float(std20.iloc[-1] * 4 / mean20.iloc[-1] * 100) if _safe_float(mean20.iloc[-1]) > 0 else 0
    history = (std20 * 4 / mean20.replace(0, np.nan) * 100).dropna().tail(120)
    percentile = float((history <= bandwidth).mean() * 100) if len(history) else 50.0
    volume10 = _safe_float(df["Volume"].tail(10).mean())
    previous10 = _safe_float(df["Volume"].iloc[-20:-10].mean())
    volume_ratio = volume10 / previous10 if previous10 > 0 else 1.0
    distance_atr = abs(price - poc60) / atr20 if poc60 and atr20 > 0 else 99.0
    factors = {
        "atr_contracting": atr20 > 0 and atr60 > 0 and atr20 <= atr60 * 0.85,
        "range_contracting": range60 > 0 and range10 <= range60 * 0.45,
        "bandwidth_low": percentile <= 30,
        "close_near_poc60": distance_atr <= 1.0,
        "volume_contracting": volume_ratio <= 0.90,
    }
    score = sum(20 for value in factors.values() if value)
    return {
        "state": "COMPRESSED" if score >= 60 else "BUILDING" if score >= 40 else "NONE",
        "score": score,
        "atr20_pct": round(atr20 / price * 100, 2) if price > 0 else 0,
        "atr20_vs_atr60": round(atr20 / atr60, 3) if atr60 > 0 else 0,
        "range10_pct": round(range10, 2),
        "range60_pct": round(range60, 2),
        "bandwidth_percentile": round(percentile, 1),
        "volume10_vs_previous10": round(volume_ratio, 3),
        "distance_from_poc60_atr": round(distance_atr, 2),
        "factors": factors,
    }


def _bottom_state(df, profiles, compression, atr):
    price = _safe_float(df["Close"].iloc[-1])
    annual = df.tail(252)
    high252 = _safe_float(annual["High"].max())
    low252 = _safe_float(annual["Low"].min())
    drawdown = (price - high252) / high252 * 100 if high252 > 0 else 0
    range_position = (price - low252) / (high252 - low252) * 100 if high252 > low252 else 50
    recent_low = _safe_float(df["Low"].tail(20).min())
    prior_low = _safe_float(df["Low"].iloc[-60:-20].min()) if len(df) >= 60 else recent_low
    low_change = (recent_low - prior_low) / prior_low * 100 if prior_low > 0 else 0
    down_volume = _safe_float(df.loc[df["Close"] < df["Open"], "Volume"].tail(10).mean())
    up_volume = _safe_float(df.loc[df["Close"] >= df["Open"], "Volume"].tail(10).mean())
    ratio = up_volume / down_volume if down_volume > 0 else 1.0
    poc20 = profiles.get("poc20") or {}
    poc60 = profiles.get("poc60") or {}
    location_valid = drawdown <= -25 or range_position <= 20
    factors = {
        "max_location_valid": location_valid,
        "no_material_new_low": low_change >= -2.0,
        "poc20_not_falling": poc20.get("migration") in ("UP", "STABLE"),
        "poc60_not_falling": poc60.get("migration") in ("UP", "STABLE"),
        "compression_present": compression.get("score", 0) >= 40,
        "up_volume_dominant": ratio >= 1.05,
    }
    confirmations = sum(1 for key, value in factors.items() if key != "max_location_valid" and value)
    state = "ACCUMULATING" if location_valid and confirmations >= 4 else "BOTTOM_BUILDING" if location_valid and confirmations >= 2 else "MARKDOWN" if drawdown <= -20 else "NEUTRAL"
    depth = "CAPITULATION" if drawdown <= -70 else "DEEP" if drawdown <= -50 else "DEPRESSED" if drawdown <= -30 else "NORMAL"
    return {
        "state": state,
        "depth": depth,
        "drawdown_52w_pct": round(drawdown, 2),
        "range_position_52w": round(range_position, 1),
        "distance_from_52w_low_pct": round((price - low252) / low252 * 100, 2) if low252 > 0 else 0,
        "recent_low": round(recent_low, 2),
        "invalidation_price": round(max(0, recent_low - max(atr * 0.25, price * 0.003)), 2),
        "up_down_volume_ratio": round(ratio, 2),
        "factors": factors,
    }


def _detect_speculative_volume_pocket(df, profiles, structural_profiles, active_base, atr):
    price = _safe_float(df["Close"].iloc[-1])
    if len(df) < 90 or atr <= 0:
        return None
    best = None
    for length in (40, 60, 90, 120):
        if len(df) < length + 20:
            continue
        window = df.tail(length).reset_index(drop=True)
        lows = window["Low"].to_numpy(dtype=float)
        highs = window["High"].to_numpy(dtype=float)
        closes = window["Close"].to_numpy(dtype=float)
        swing_lows = _swing_points(lows, 2, 2, "low")
        swing_highs = _swing_points(highs, 2, 2, "high")
        if len(swing_lows) < 2 or len(swing_highs) < 2:
            continue
        base_low = float(np.min(lows))
        recent_high = float(np.max(highs))
        profile = _volume_profile(window, bins=56)
        if not profile:
            continue
        high_prices = np.array([highs[index] for index in swing_highs[-6:]], dtype=float)
        tolerance = max(atr * 0.45, float(np.median(high_prices)) * 0.008)
        clusters = []
        for value in sorted(high_prices):
            matched = False
            for cluster in clusters:
                if abs(value - np.median(cluster)) <= tolerance:
                    cluster.append(float(value))
                    matched = True
                    break
            if not matched:
                clusters.append([float(value)])
        tested = [cluster for cluster in clusters if len(cluster) >= 2]
        if not tested:
            continue
        neck_candidates = [cluster for cluster in tested if float(np.median(cluster)) >= profile["poc"] - atr * 0.35]
        if not neck_candidates:
            continue
        neck_cluster = max(neck_candidates, key=lambda cluster: float(np.median(cluster)))
        neck = float(np.median(neck_cluster))
        neck_low = neck - tolerance * 0.5
        neck_high = neck + tolerance * 0.5
        breakout_indices = [
            index for index in range(1, len(window))
            if closes[index] > neck_high + atr * 0.15 and closes[index - 1] <= neck_high
        ]
        if not breakout_indices:
            continue
        breakout_index = breakout_indices[-1]
        breakout_age = len(window) - 1 - breakout_index
        if breakout_age > 45:
            continue
        post_high_index = int(breakout_index + np.argmax(highs[breakout_index:]))
        post_high = float(highs[post_high_index])
        expansion_atr = (post_high - neck) / atr
        if expansion_atr < 1.0:
            continue
        upper_nodes = []
        for structural in structural_profiles:
            for key in ("poc", "vah"):
                level = _safe_float(structural.get(key))
                if level > neck + atr * 0.50:
                    upper_nodes.append(level)
        rolling120 = profiles.get("poc120") or {}
        for key in ("poc", "vah"):
            level = _safe_float(rolling120.get(key))
            if level > neck + atr * 0.50:
                upper_nodes.append(level)
        pre_breakout_highs = [float(highs[index]) for index in swing_highs if index < breakout_index and highs[index] > neck + atr * 0.50]
        upper_nodes.extend(pre_breakout_highs)
        first_target = min(upper_nodes) if upper_nodes else neck + max(atr * 2.0, (neck - base_low) * 0.50)
        target_reached = post_high >= first_target - atr * 0.20
        target_rejected = target_reached and price <= first_target - atr * 0.50
        returned_below_neck = price < neck_low - atr * 0.20
        near_neck = abs(price - neck) <= atr * 0.75
        round_trip = target_reached and price <= neck + atr * 0.25
        pocket_open = first_target > neck and (first_target - neck) / atr >= 1.0
        if returned_below_neck:
            state = "SPECULATION_FAILED"
        elif round_trip:
            state = "SPECULATIVE_ROUND_TRIP"
        elif target_rejected and near_neck:
            state = "SPECULATIVE_RETEST"
        elif target_rejected:
            state = "FIRST_HVN_REJECTION"
        elif target_reached:
            state = "FIRST_HVN_TARGET_REACHED"
        else:
            state = "VOLUME_POCKET_EXPANSION"
        quality = 0
        quality += 25 if len(neck_cluster) >= 3 else 15
        quality += 20 if pocket_open else 0
        quality += 20 if profile["poc"] <= neck + atr * 0.50 else 10
        quality += 20 if expansion_atr >= 2.0 else 10
        quality += 15 if length <= 90 else 8
        result = {
            "type": "SPECULATIVE_VOLUME_POCKET",
            "state": state,
            "window_days": length,
            "base_low": round(base_low, 2),
            "base_poc": profile["poc"],
            "neck_center": round(neck, 2),
            "neck_low": round(neck_low, 2),
            "neck_high": round(neck_high, 2),
            "neck_tests": len(neck_cluster),
            "breakout_date": window["datetime"].iloc[breakout_index].strftime("%Y-%m-%d"),
            "breakout_age_days": breakout_age,
            "post_breakout_high": round(post_high, 2),
            "expansion_atr": round(expansion_atr, 2),
            "first_hvn_target": round(first_target, 2),
            "target_reached": target_reached,
            "target_rejected": target_rejected,
            "near_neck": near_neck,
            "returned_below_neck": returned_below_neck,
            "round_trip": round_trip,
            "pocket_open": pocket_open,
            "quality_score": min(100, quality),
            "partial_profit_required": target_reached,
            "runner_allowed": target_reached and not returned_below_neck,
            "runner_exit_required": returned_below_neck,
            "invalidation_price": round(neck_low - atr * 0.25, 2),
        }
        if best is None or result["quality_score"] > best["quality_score"]:
            best = result
    return best


def _market_phase_gates_v141(df, profiles, bottom, structural_profiles, active_base, structural_base, speculative_setup, atr):
    weekly = _weekly_frame(df.tail(min(1000, len(df))))
    price = _safe_float(df["Close"].iloc[-1])
    annual = df.tail(252)
    high252 = _safe_float(annual["High"].max())
    low252 = _safe_float(annual["Low"].min())
    range_position = (price - low252) / (high252 - low252) * 100 if high252 > low252 else 50.0
    drawdown = (price - high252) / high252 * 100 if high252 > 0 else 0.0
    weekly_close = weekly["Close"] if len(weekly) else pd.Series(dtype=float)
    weekly_rsi = 50.0
    if len(weekly_close) >= 15:
        delta = weekly_close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        weekly_rsi = _safe_float((100 - (100 / (1 + rs))).iloc[-1], 50.0)
    recent_low = _safe_float(weekly["Low"].tail(4).min()) if len(weekly) >= 4 else _safe_float(df["Low"].tail(20).min())
    prior_low = _safe_float(weekly["Low"].iloc[-12:-4].min()) if len(weekly) >= 12 else recent_low
    new_weekly_low = recent_low < prior_low - max(atr * 0.25, prior_low * 0.005)
    weekly_ema20_series = weekly_close.ewm(span=20).mean() if len(weekly_close) else pd.Series([price])
    weekly_ema20 = _safe_float(weekly_ema20_series.iloc[-1], price)
    weekly_ema20_prev = _safe_float(weekly_ema20_series.iloc[-4], weekly_ema20) if len(weekly_ema20_series) >= 4 else weekly_ema20
    weekly_ema20_falling = weekly_ema20 < weekly_ema20_prev * 0.995
    poc20 = profiles.get("poc20") or {}
    poc60 = profiles.get("poc60") or {}
    local_high = _safe_float(df["High"].iloc[-20:-5].max()) if len(df) >= 25 else _safe_float(df["High"].tail(20).max())
    local_break = price > local_high + atr * 0.10
    higher_low = bool(_safe_float(df["Low"].tail(10).min()) >= _safe_float(df["Low"].iloc[-30:-10].min()) * 0.98) if len(df) >= 30 else False
    weekly_rsi_turn = bool(weekly_rsi >= 35 and len(weekly_close) >= 3 and weekly_close.iloc[-1] >= weekly_close.iloc[-2])
    base_trigger = bool(active_base and active_base.get("state") in ("NECK_BREAKOUT", "NECK_RETEST"))
    rounding_state = structural_base.get("state") if structural_base else None
    structural_trigger = rounding_state in ("ROUNDING_NECK_BREAKOUT", "POC_NECK_RETEST_CONFIRMED", "SECOND_LEG_REENTRY")
    retest_in_progress = rounding_state == "POC_NECK_RETEST_IN_PROGRESS"
    master_reaction = any(
        profile.get("distance_atr", 99) <= 0.75 and profile.get("status") in ("FIRST_TEST", "RECLAIMED")
        for profile in structural_profiles
    )
    reaction_candle = bool(df["Close"].iloc[-1] > df["Open"].iloc[-1] and df["Close"].iloc[-1] >= df["High"].iloc[-1] - (df["High"].iloc[-1] - df["Low"].iloc[-1]) * 0.35)
    selling_recent = _safe_float(df.loc[df["Close"] < df["Open"], "Volume"].tail(5).mean())
    selling_prior = _safe_float(df.iloc[-20:-5].loc[df.iloc[-20:-5]["Close"] < df.iloc[-20:-5]["Open"], "Volume"].mean()) if len(df) >= 20 else 0.0
    selling_volume_contracting = selling_prior <= 0 or selling_recent <= selling_prior * 0.95
    momentum_signals = {
        "no_new_weekly_low": not new_weekly_low,
        "poc20_supportive": poc20.get("migration") in ("UP", "STABLE"),
        "poc60_supportive": poc60.get("migration") in ("UP", "STABLE"),
        "higher_low": higher_low,
        "local_high_break": bool(local_break),
        "weekly_rsi_turn": weekly_rsi_turn,
        "base_trigger": base_trigger,
        "structural_trigger": bool(structural_trigger),
        "master_poc_reaction": master_reaction,
        "reaction_candle": reaction_candle,
        "selling_volume_contracting": selling_volume_contracting,
    }
    momentum_count = sum(1 for value in momentum_signals.values() if value)
    momentum_change = bool(not new_weekly_low and momentum_count >= 5 and (local_break or base_trigger or structural_trigger or master_reaction))
    falling_knife = bool(drawdown <= -25 and new_weekly_low and weekly_ema20_falling and not momentum_change)
    nearest_master_below = None
    below = [profile for profile in structural_profiles if profile.get("poc", 0) < price]
    if below:
        nearest_master_below = max(below, key=lambda profile: profile.get("poc", 0))
    mature_markup = bool(range_position >= 80 and drawdown > -15 and price > weekly_ema20 and not retest_in_progress)
    range_bottom = bool(bottom.get("range_position_52w", 50) <= 20 and drawdown > -25)
    deep_drawdown = bool(drawdown <= -25)
    speculative_failed = bool(speculative_setup and speculative_setup.get("state") in ("SPECULATION_FAILED", "SPECULATIVE_ROUND_TRIP"))
    if mature_markup:
        phase = "MATURE_MARKUP_BLOCK"
    elif falling_knife:
        phase = "FALLING_KNIFE_WAIT"
    elif retest_in_progress:
        phase = "RETEST_WAITING_CONFIRMATION"
    elif speculative_failed:
        phase = "SPECULATION_COMPLETED"
    elif deep_drawdown and momentum_change:
        phase = "DEEP_REVERSAL"
    elif deep_drawdown:
        phase = "DEEP_DRAWDOWN_WAIT"
    elif range_bottom and momentum_change:
        phase = "RANGE_BOTTOM_REVERSAL"
    elif range_bottom:
        phase = "RANGE_BOTTOM_WAIT"
    elif master_reaction and momentum_change:
        phase = "MASTER_POC_REVERSAL"
    else:
        phase = "NEUTRAL"
    return {
        "phase": phase,
        "deep_drawdown": deep_drawdown,
        "range_bottom": range_bottom,
        "falling_knife_block": falling_knife,
        "mature_markup_block": mature_markup,
        "retest_in_progress_block": retest_in_progress,
        "speculation_completed": speculative_failed,
        "momentum_change": momentum_change,
        "momentum_score": momentum_count,
        "momentum_signals": momentum_signals,
        "weekly_rsi": round(weekly_rsi, 1),
        "weekly_ema20": round(weekly_ema20, 2),
        "weekly_ema20_falling": weekly_ema20_falling,
        "new_weekly_low": new_weekly_low,
        "range_position_52w": round(range_position, 1),
        "waiting_master_poc": bool(falling_knife and nearest_master_below),
        "next_master_poc": round(nearest_master_below.get("poc"), 2) if nearest_master_below else None,
        "next_master_poc_status": nearest_master_below.get("status") if nearest_master_below else None,
        "reaction_candle": reaction_candle,
        "selling_volume_contracting": selling_volume_contracting,
    }

def _fit_descending_trendline(df, timeframe, atr, lookback):
    if df is None or len(df) < 30:
        return None
    window = df.tail(min(lookback, len(df))).reset_index(drop=True)
    highs = window["High"].to_numpy(dtype=float)
    swing_highs = _swing_points(highs, 2, 2, "high")
    if len(swing_highs) < 2:
        return None
    candidates = swing_highs[-6:]
    pairs = []
    for i in range(len(candidates) - 1):
        for j in range(i + 1, len(candidates)):
            left, right = candidates[i], candidates[j]
            if right - left < 3 or highs[right] >= highs[left] * 0.995:
                continue
            slope = (highs[right] - highs[left]) / (right - left)
            intercept = highs[left] - slope * left
            residuals = []
            touches = 0
            for index in candidates:
                line = intercept + slope * index
                distance = abs(highs[index] - line)
                residuals.append(distance)
                if distance <= atr * 0.50:
                    touches += 1
            pairs.append((touches, -float(np.mean(residuals)), slope, intercept, left, right))
    if not pairs:
        return None
    touches, _, slope, intercept, left, right = max(pairs, key=lambda item: (item[0], item[1]))
    current_index = len(window) - 1
    current_level = intercept + slope * current_index
    previous_level = intercept + slope * (current_index - 1)
    close = _safe_float(window["Close"].iloc[-1])
    previous_close = _safe_float(window["Close"].iloc[-2])
    buffer = max(atr * 0.15, current_level * 0.003)
    breakout = close > current_level + buffer and previous_close <= previous_level + buffer
    distance_atr = (current_level - close) / atr if atr > 0 else 99.0
    return {
        "timeframe": timeframe,
        "state": "BREAKOUT_CONFIRMED" if breakout else "BREAKOUT_PENDING" if distance_atr <= 0.75 else "ACTIVE",
        "current_level": round(current_level, 4),
        "trigger_price": round(current_level + buffer, 4),
        "slope_per_bar": round(slope, 6),
        "touches": int(touches),
        "distance_atr": round(distance_atr, 2),
        "breakout": bool(breakout),
        "anchor_1_date": window["datetime"].iloc[left].strftime("%Y-%m-%dT%H:%M:%S"),
        "anchor_2_date": window["datetime"].iloc[right].strftime("%Y-%m-%dT%H:%M:%S"),
    }


def _multi_timeframe_plan(daily, bars_4h, structural_base, active_base, profiles, bottom, atr):
    weekly = _weekly_frame(daily.tail(min(1000, len(daily))))
    weekly_atr = _safe_float(_atr_series(weekly, 14).iloc[-1], atr * 2.2) if len(weekly) >= 15 else atr * 2.2
    line_weekly = _fit_descending_trendline(weekly, "1W", weekly_atr, 65)
    line_daily = _fit_descending_trendline(daily, "1D", atr, 160)
    atr_4h = None
    line_4h = None
    if bars_4h is not None and len(bars_4h) >= 40:
        atr_4h = _safe_float(_atr_series(bars_4h, 14).iloc[-1], atr * 0.45)
        line_4h = _fit_descending_trendline(bars_4h, "4H", atr_4h, 180)
    primary = line_weekly if line_weekly and line_weekly.get("state") in ("BREAKOUT_PENDING", "BREAKOUT_CONFIRMED") else line_daily
    neck_level = None
    if structural_base:
        neck_level = structural_base.get("neck_high") or structural_base.get("neck_center")
    elif active_base:
        neck_level = active_base.get("neck_high") or active_base.get("neck_center")
    candidate_levels = [level for level in [neck_level, primary.get("trigger_price") if primary else None] if level]
    trigger_price = max(candidate_levels) if candidate_levels else None
    trigger_source = None
    structure_anchor = None
    if trigger_price:
        trendline_level = _safe_float(primary.get("trigger_price")) if primary else 0.0
        if neck_level and _safe_float(neck_level) >= trendline_level:
            neck_source = structural_base if structural_base else active_base
            trigger_source = "NECK_ROUNDING" if structural_base else "NECK_ACTIVE_BASE"
            structure_anchor = {
                "type": trigger_source,
                "neck_center": neck_source.get("neck_center"),
                "neck_high": neck_source.get("neck_high"),
                "base_low": neck_source.get("base_low"),
                "breakout_date": neck_source.get("breakout_date"),
            }
        else:
            trigger_source = f"TRENDLINE_{primary.get('timeframe')}"
            structure_anchor = {
                "type": trigger_source,
                "anchor_1_date": primary.get("anchor_1_date"),
                "anchor_2_date": primary.get("anchor_2_date"),
                "slope_per_bar": primary.get("slope_per_bar"),
            }
    current_price = _safe_float(daily["Close"].iloc[-1])
    daily_confirmed = bool(trigger_price and current_price > trigger_price)
    available_4h = bars_4h is not None and len(bars_4h) >= 40
    execution_confirmed = bool(line_4h and line_4h.get("breakout")) if line_4h else False
    execution_retest = False
    if bars_4h is not None and len(bars_4h) >= 20 and trigger_price:
        recent = bars_4h.tail(12)
        touched = bool((recent["Low"] <= trigger_price + (atr_4h or atr) * 0.25).any())
        held = _safe_float(recent["Close"].iloc[-1]) >= trigger_price - (atr_4h or atr) * 0.15
        higher_low = _safe_float(recent["Low"].tail(4).min()) > _safe_float(recent["Low"].iloc[:8].min())
        execution_retest = touched and held and higher_low
    latest = daily.iloc[-1]
    candle_range = max(_safe_float(latest["High"]) - _safe_float(latest["Low"]), atr * 0.10)
    close_location = (_safe_float(latest["Close"]) - _safe_float(latest["Low"])) / candle_range
    volume20 = _safe_float(daily["Volume"].tail(20).mean())
    relative_volume = _safe_float(latest["Volume"]) / volume20 if volume20 > 0 else 1.0
    daily_fallback_confirmed = bool(
        daily_confirmed
        and current_price >= trigger_price + atr * 0.20
        and close_location >= 0.65
        and relative_volume >= 1.05
    ) if trigger_price else False
    weekly_setup = bool(structural_base or bottom.get("drawdown_52w_pct", 0) <= -25)
    execution_mode = "4H_REFINED" if available_4h else "DAILY_FALLBACK"
    state = "DETECTED"
    if weekly_setup and trigger_price and current_price < trigger_price:
        state = "ARMED"
    if daily_confirmed:
        state = "TRIGGERED"
    if daily_confirmed and available_4h and (execution_confirmed or execution_retest):
        state = "CONFIRMED_4H"
    elif daily_fallback_confirmed and not available_4h:
        state = "CONFIRMED_DAILY"
    max_entry = round(trigger_price + atr * 0.75, 4) if trigger_price else None
    if state in ("TRIGGERED", "CONFIRMED_4H", "CONFIRMED_DAILY") and max_entry and current_price > max_entry:
        state = "WAIT_RETEST"
    invalidation = None
    for source in (active_base, structural_base):
        if source and source.get("invalidation_price"):
            invalidation = source.get("invalidation_price")
            break
    return {
        "weekly_context": {
            "setup_valid": weekly_setup,
            "structural_state": structural_base.get("state") if structural_base else None,
            "primary_trendline": line_weekly,
        },
        "daily_confirmation": {
            "trendline": line_daily,
            "trigger_price": round(trigger_price, 4) if trigger_price else None,
            "confirmed": daily_confirmed,
            "maximum_entry_price": max_entry,
        },
        "execution_4h": {
            "available": available_4h,
            "bars": len(bars_4h) if bars_4h is not None else 0,
            "trendline": line_4h,
            "breakout_confirmed": execution_confirmed,
            "retest_confirmed": execution_retest,
        },
        "entry_plan": {
            "status": state,
            "trigger_type": "DESCENDING_TRENDLINE_OR_NECK_BREAKOUT",
            "trigger_source": trigger_source,
            "structure_anchor": structure_anchor,
            "atr14": round(atr, 4),
            "trigger_price": round(trigger_price, 4) if trigger_price else None,
            "maximum_entry_price": max_entry,
            "invalidation_price": invalidation,
            "requires_daily_close": True,
            "requires_4h_execution": available_4h,
            "execution_mode": execution_mode,
            "daily_fallback_confirmed": daily_fallback_confirmed,
            "daily_close_location": round(close_location, 3),
            "daily_relative_volume": round(relative_volume, 2),
            "expiration_bars": 15,
            "order_action": "PLACE_CONDITIONAL_BUY" if state == "ARMED" else "BUY_ALLOWED" if state in ("CONFIRMED_4H", "CONFIRMED_DAILY") else "WAIT",
        },
    }


def _rebound_quality(df, profiles, bottom, phase, atr):
    """
    5 ingredienti per riconoscere un rimbalzo (Massimo Rea style) + tempo all'inferno.
    Ritorna score 0-100 e dettagli.
    """
    if df is None or len(df) < 30 or atr <= 0:
        return {"score": 0, "ingredients": {}, "hell_days": 0, "quality": "NONE"}

    price = _safe_float(df["Close"].iloc[-1])
    last = df.iloc[-1]
    high = _safe_float(last["High"])
    low = _safe_float(last["Low"])
    open_ = _safe_float(last["Open"])
    close = _safe_float(last["Close"])
    volume = _safe_float(last["Volume"])
    vol20 = _safe_float(df["Volume"].tail(20).mean())
    range_ = high - low
    body = abs(close - open_)
    upper_wick = high - max(close, open_)
    lower_wick = min(close, open_) - low

    # 1. POC support / proximity
    poc60 = (profiles.get("poc60") or {}).get("poc") or 0
    poc20 = (profiles.get("poc20") or {}).get("poc") or 0
    poc_dist = min(
        abs(price - poc60) / atr if poc60 else 99,
        abs(price - poc20) / atr if poc20 else 99,
    )
    poc_ok = poc_dist <= 1.2

    # 2. Candela Siffredi (forte breakout: range ampio + close forte + body dominante)
    siffredi = bool(
        range_ >= atr * 1.4
        and close > open_
        and body >= range_ * 0.55
        and upper_wick <= range_ * 0.30
        and close >= high - range_ * 0.25
    )

    # 3. Volume sulla candela di rottura
    vol_ok = bool(volume >= vol20 * 1.3) if vol20 > 0 else False

    # 4. Base / accumulo
    base_ok = bottom.get("state") in ("ACCUMULATING", "BOTTOM_BUILDING") or phase.get("momentum_score", 0) >= 4

    # 5. Cambio di momentum
    mom_ok = bool(phase.get("momentum_change"))

    ingredients = {
        "poc_support": poc_ok,
        "siffredi_candle": siffredi,
        "volume_confirm": vol_ok,
        "base_accumulation": base_ok,
        "momentum_change": mom_ok,
    }
    count = sum(1 for v in ingredients.values() if v)
    score = int(count / 5 * 100)

    # Tempo all'inferno: barre consecutive sotto il massimo recente (o sotto EMA20 se disponibile)
    hell_days = 0
    high_look = _safe_float(df["High"].tail(120).max()) if len(df) >= 30 else price
    for i in range(len(df) - 1, max(0, len(df) - 120), -1):
        if _safe_float(df["Close"].iloc[i]) < high_look * 0.92:
            hell_days += 1
        else:
            break

    drawdown = bottom.get("drawdown_52w_pct", 0)
    # Qualità
    if count >= 4 and drawdown <= -25:
        quality = "STRONG"
    elif count >= 3 and drawdown <= -15:
        quality = "GOOD"
    elif count >= 2:
        quality = "WEAK"
    else:
        quality = "NONE"

    return {
        "score": score,
        "ingredients": ingredients,
        "ingredients_hit": count,
        "hell_days": hell_days,
        "drawdown_pct": drawdown,
        "quality": quality,
        "siffredi_range_atr": round(range_ / atr, 2) if atr else 0,
        "volume_ratio": round(volume / vol20, 2) if vol20 else 0,
    }


def _decline_reversal(df, atr):
    """The only long Max sends: the decline has stopped, volume built a base,
    the POC shifted up, and a breakout candle says the stock has left."""
    if df is None or len(df) < 80 or atr <= 0:
        return {"ready": False, "missing": ["DECLINE_TOO_SHORT"]}
    window = df.tail(420).reset_index(drop=True)
    highs = window["High"].to_numpy(dtype=float)
    lows = window["Low"].to_numpy(dtype=float)
    closes = window["Close"].to_numpy(dtype=float)
    opens = window["Open"].to_numpy(dtype=float)
    volumes = np.maximum(window["Volume"].to_numpy(dtype=float), 0.0)
    count = len(window)
    peak = int(np.argmax(highs))
    last = float(closes[-1])
    if peak < count - 8 and last <= float(highs[peak]) * 0.90:
        origin = peak
    else:
        origin = 0
        for index in range(count - 15, 6, -1):
            if highs[index] < np.max(highs[max(0, index - 6):index + 7]):
                continue
            if float(np.min(lows[index:])) <= float(highs[index]) * 0.88:
                origin = index
                break
        if origin == 0 and peak < count - 8:
            origin = peak
    trough = origin + int(np.argmin(lows[origin:]))
    trough_price = float(lows[trough])
    peak_price = float(highs[origin])
    drawdown = (peak_price - trough_price) / peak_price if peak_price > 0 else 0.0
    stopped = trough <= count - 8 and float(np.min(lows[-8:])) >= trough_price * 0.994
    momentum = (
        last > float(closes[-6])
        and last >= trough_price + atr * 0.4
        and last >= float(pd.Series(closes).ewm(span=10, adjust=False).mean().iloc[-1])
    )
    base = window.iloc[trough:max(trough + 1, count - 3)]
    accumulation = False
    if len(base) >= 10 and drawdown >= 0.12:
        span = float(base["High"].max()) - float(base["Low"].min())
        zone = float(base["Low"].min()) + span * 0.40
        traded = float(base["Volume"].sum())
        at_lows = float(base.loc[base["Low"] <= zone, "Volume"].sum()) if traded else 0.0
        accumulation = traded > 0 and at_lows >= traded * 0.28
    recent = window.iloc[max(trough, count - 25):]
    prior = window.iloc[max(origin, trough - 40):trough]
    poc_recent = (_volume_profile(recent, bins=32) or {}).get("poc") or 0
    poc_prior = (_volume_profile(prior, bins=32) or {}).get("poc") or 0 if len(prior) >= 12 else 0
    poc_shift = poc_recent > 0 and poc_prior > 0 and poc_recent >= poc_prior * 1.01 and poc_recent >= trough_price
    shelf_end = max(trough + 1, count - 10)
    shelf = float(np.max(highs[trough:shelf_end])) if shelf_end > trough else trough_price
    average = float(np.mean(volumes[-20:])) or 1.0
    breakout = False
    for index in range(max(trough + 3, count - 10), count):
        candle_range = float(highs[index] - lows[index])
        if (
            closes[index] > opens[index]
            and closes[index] > shelf
            and candle_range >= atr * 0.5
            and closes[index] >= lows[index] + candle_range * 0.50
            and volumes[index] >= average
        ):
            breakout = True
            break
    holding = last >= shelf * 0.99
    missing = []
    if drawdown < 0.12:
        missing.append("NO_DRAWDOWN")
    if not stopped:
        missing.append("PRICE_NOT_STOPPED")
    if not momentum:
        missing.append("NO_MOMENTUM_CHANGE")
    if not accumulation:
        missing.append("NO_VOLUME_BASE")
    if not poc_shift:
        missing.append("NO_POC_SHIFT")
    if not (breakout and holding):
        missing.append("NO_BREAKOUT_CANDLE")
    master = _volume_profile(window.iloc[origin:], bins=48) or {}
    return {
        "ready": not missing,
        "missing": missing,
        "drawdown_pct": round(drawdown * 100, 1),
        "peak": round(peak_price, 2),
        "trough": round(trough_price, 2),
        "master_poc": master.get("poc"),
        "poc_now": round(float(poc_recent), 2) if poc_recent else None,
        "poc_before": round(float(poc_prior), 2) if poc_prior else None,
        "stopped": bool(stopped),
        "momentum_change": bool(momentum),
        "accumulation": bool(accumulation),
        "poc_shift": bool(poc_shift),
        "breakout_candle": bool(breakout and holding),
        "shelf": round(shelf, 2),
    }


def analyze_max_strategy(df, bars_4h=None, as_of=None, cycle=None, gates=None):
    if df is None or len(df) < 140:
        return {"status": "INSUFFICIENT_DATA", "bars": 0 if df is None else len(df), "data_eligible": False, "strategy_eligible": False, "trade_ready": False}
    data = df.copy().sort_values("datetime").reset_index(drop=True)
    quality = _data_quality(data, as_of)
    price = _safe_float(data["Close"].iloc[-1])
    atr_series = _atr_series(data, 14)
    atr = _safe_float(atr_series.iloc[-1], price * 0.02)
    profiles = {"poc20": _rolling_profile(data, 20), "poc60": _rolling_profile(data, 60), "poc120": _rolling_profile(data, 120)}
    for profile in profiles.values():
        if profile and profile.get("poc", 0) > 0:
            signed = (price - profile["poc"]) / profile["poc"] * 100
            profile["signed_distance_pct"] = round(signed, 2)
            profile["distance_atr"] = round(abs(price - profile["poc"]) / atr, 2) if atr > 0 else 99
            profile["price_position"] = "ABOVE" if signed > 0.25 else "BELOW" if signed < -0.25 else "AT_POC"
    compression = _compression(data, atr_series, (profiles.get("poc60") or {}).get("poc"))
    bottom = _bottom_state(data, profiles, compression, atr)
    structural = _structural_profiles(data, atr)
    active_base = _detect_active_base(data, atr)
    structural_base = _detect_weekly_rounding_base_v131(data, atr)
    speculative_setup = _detect_speculative_volume_pocket(data, profiles, structural, active_base, atr)
    phase = _market_phase_gates_v141(data, profiles, bottom, structural, active_base, structural_base, speculative_setup, atr)
    gate_settings = {**DEFAULT_CYCLE_GATES, **(gates or {})}
    cycle_gate = _cycle_gates(cycle, structural_base, gate_settings)
    overhead_level, overhead_headroom_atr = _overhead_headroom(price, atr, profiles, structural)
    cycle_gate["overhead_node"] = overhead_level
    cycle_gate["overhead_headroom_atr"] = overhead_headroom_atr
    cycle_gate["rounding_exemption_used"] = False
    if (
        gate_settings["allow_rounding_exemption"]
        and cycle_gate["rounding_exemption_eligible"]
        and phase["mature_markup_block"]
    ):
        phase["mature_markup_block"] = False
        phase["phase"] = "ROUNDING_BASE_BREAKOUT"
        cycle_gate["rounding_exemption_used"] = True
    cycle_gate["upper_block"] = bool(gate_settings["apply_upper_block"] and cycle_gate["upper_extended"])
    min_headroom = _safe_float(gate_settings.get("min_headroom_atr"))
    cycle_gate["headroom_block"] = bool(
        min_headroom > 0 and overhead_headroom_atr is not None and overhead_headroom_atr < min_headroom
    )
    mtf_plan = _multi_timeframe_plan(data, bars_4h, structural_base, active_base, profiles, bottom, atr)
    entry_plan = mtf_plan["entry_plan"]
    trigger_price = entry_plan.get("trigger_price")
    maximum_entry_price = entry_plan.get("maximum_entry_price")
    invalidation_price = entry_plan.get("invalidation_price")
    plan_quality_rejections = []
    if trigger_price is not None and _safe_float(trigger_price) <= 0:
        plan_quality_rejections.append("INVALID_TRIGGER")
    if trigger_price is not None and price > 0:
        trigger_ratio = _safe_float(trigger_price) / price
        if trigger_ratio < 0.25 or trigger_ratio > 4.0:
            plan_quality_rejections.append("CORPORATE_ACTION_SUSPECTED")
    if trigger_price is not None and maximum_entry_price is not None:
        if _safe_float(maximum_entry_price) <= _safe_float(trigger_price):
            plan_quality_rejections.append("INVALID_LEVEL_ORDER")
    if invalidation_price is not None:
        invalidation_value = _safe_float(invalidation_price)
        if invalidation_value <= 0:
            plan_quality_rejections.append("INVALID_LEVEL_ORDER")
        elif price <= invalidation_value:
            plan_quality_rejections.append("ALREADY_INVALIDATED")
        elif trigger_price is not None and invalidation_value >= _safe_float(trigger_price):
            plan_quality_rejections.append("INVALID_LEVEL_ORDER")
    if plan_quality_rejections:
        entry_plan["status"] = "BLOCKED"
        entry_plan["order_action"] = "WAIT"
    qualified_profiles = [profile for profile in structural if profile.get("distance_atr", 99) <= 0.75 and profile.get("status") in ("VIRGIN", "FIRST_TEST", "RECLAIMED") and profile.get("impulse_move_pct", 0) >= 20 and profile.get("bars", 0) >= 20]
    active_structural_profile = min(qualified_profiles, key=lambda profile: profile.get("distance_atr", 99)) if qualified_profiles else None
    structural_event = None
    if active_structural_profile:
        status = active_structural_profile.get("status")
        structural_event = "MASTER_POC_RECLAIM" if status == "RECLAIMED" else "MASTER_POC_FIRST_TEST" if status == "FIRST_TEST" else "MASTER_POC_CONTACT"
    strategy_type = "MAX_DEEP_REVERSAL" if phase["phase"] == "DEEP_REVERSAL" else "RANGE_BOTTOM_REVERSAL" if phase["phase"] == "RANGE_BOTTOM_REVERSAL" else "MASTER_POC_RETURN" if phase["phase"] == "MASTER_POC_REVERSAL" else "ROUNDING_BASE_BREAKOUT" if phase["phase"] == "ROUNDING_BASE_BREAKOUT" else None
    triggers = []
    if structural_event:
        triggers.append(structural_event)
    if active_base and active_base.get("state") in ("NECK_BREAKOUT", "NECK_RETEST"):
        triggers.append(active_base["state"])
    elif active_base and active_base.get("state") == "NECK_TEST":
        triggers.append("ACCUMULATION_NECK_TEST")
    if structural_base and structural_base.get("state") in ("ROUNDING_NECK_BREAKOUT", "POC_NECK_RETEST_IN_PROGRESS", "POC_NECK_RETEST_CONFIRMED", "SECOND_LEG_REENTRY", "CORRECTION_ORIGIN_REACHED", "CORRECTION_ORIGIN_REJECTION", "FAILED_ROUNDING_BREAKOUT"):
        triggers.append(structural_base["state"])
    if speculative_setup:
        triggers.append(speculative_setup["state"])
    if compression.get("state") == "COMPRESSED":
        triggers.append("COMPRESSION_READY")
    if profiles.get("poc20") and profiles["poc20"].get("migration") == "UP":
        triggers.append("POC20_MIGRATION_UP")
    data_rejections = []
    if quality["status"] != "OK": data_rejections.append("DATA_QUALITY_FAILED")
    if quality.get("is_stale"): data_rejections.append("STALE_OR_DELISTED")
    if quality.get("corporate_action_suspected"): data_rejections.append("CORPORATE_ACTION_SUSPECTED")
    data_rejections.extend(plan_quality_rejections)
    if price < 2: data_rejections.append("PRICE_BELOW_2")
    data_rejections = list(dict.fromkeys(data_rejections))
    strategy_rejections = []
    if phase["falling_knife_block"]: strategy_rejections.append("FALLING_KNIFE_BLOCK")
    if phase["mature_markup_block"]: strategy_rejections.append("MATURE_MARKUP_BLOCK")
    if phase["new_weekly_low"]: strategy_rejections.append("NEW_WEEKLY_LOW_BLOCK")
    if phase["retest_in_progress_block"]: strategy_rejections.append("WAITING_REACTION_SWING")
    if not phase["momentum_change"]: strategy_rejections.append("MOMENTUM_CHANGE_REQUIRED")
    if not strategy_type: strategy_rejections.append("NO_QUALIFIED_REVERSAL")
    if cycle_gate["upper_block"]: strategy_rejections.append("CYCLE_UPPER_EXTENDED")
    if cycle_gate["headroom_block"]: strategy_rejections.append("OVERHEAD_VOLUME_TOO_CLOSE")
    executable_trigger = any(trigger in triggers for trigger in ("MASTER_POC_RECLAIM", "MASTER_POC_FIRST_TEST", "NECK_BREAKOUT", "NECK_RETEST", "ROUNDING_NECK_BREAKOUT", "POC_NECK_RETEST_CONFIRMED", "SECOND_LEG_REENTRY"))
    if not executable_trigger: strategy_rejections.append("NO_EXECUTABLE_STRUCTURAL_TRIGGER")
    score = 0
    score += 25 if bottom["depth"] == "CAPITULATION" else 18 if bottom["depth"] == "DEEP" else 10 if bottom["depth"] == "DEPRESSED" else 0
    score += 25 if bottom["state"] == "ACCUMULATING" else 15 if bottom["state"] == "BOTTOM_BUILDING" else 0
    score += compression["score"] * 0.15
    score += 20 if structural_event in ("MASTER_POC_FIRST_TEST", "MASTER_POC_RECLAIM") else 0
    score += 15 if active_base and active_base.get("state") == "NECK_RETEST" else 12 if active_base and active_base.get("state") == "NECK_BREAKOUT" else 5 if active_base and active_base.get("state") == "NECK_TEST" else 0
    score += 15 if structural_base and structural_base.get("state") == "SECOND_LEG_REENTRY" else 12 if structural_base and structural_base.get("state") == "POC_NECK_RETEST_CONFIRMED" else 8 if structural_base and structural_base.get("state") == "ROUNDING_NECK_BREAKOUT" else 0
    score += min(10, phase["momentum_score"] * 2)
    data_eligible = not data_rejections
    strategy_eligible = data_eligible and not strategy_rejections
    blocking_phase = bool(
        phase["falling_knife_block"]
        or phase["mature_markup_block"]
        or phase["new_weekly_low"]
        or phase["retest_in_progress_block"]
        or cycle_gate["upper_block"]
        or cycle_gate["headroom_block"]
    )
    weekly_plan_qualified = bool(
        strategy_eligible
        and strategy_type
        and mtf_plan["weekly_context"].get("setup_valid")
        and mtf_plan["entry_plan"].get("trigger_price")
        and mtf_plan["entry_plan"].get("invalidation_price")
        and mtf_plan["entry_plan"]["invalidation_price"] < price
        and not blocking_phase
    )
    raw_plan_status = mtf_plan["entry_plan"].get("status")
    if plan_quality_rejections:
        mtf_plan["entry_plan"]["status"] = "BLOCKED"
        mtf_plan["entry_plan"]["order_action"] = "WAIT"
    elif raw_plan_status == "ARMED" and not weekly_plan_qualified:
        mtf_plan["entry_plan"]["status"] = "DETECTED"
        mtf_plan["entry_plan"]["order_action"] = "WAIT"
    elif raw_plan_status in ("CONFIRMED_4H", "CONFIRMED_DAILY") and not weekly_plan_qualified:
        mtf_plan["entry_plan"]["status"] = "BLOCKED"
        mtf_plan["entry_plan"]["order_action"] = "WAIT"
    mtf_plan["entry_plan"]["weekly_plan_qualified"] = weekly_plan_qualified
    mtf_plan["entry_plan"]["blocking_phase"] = blocking_phase
    watch_ready = data_eligible and phase["phase"] in ("DEEP_REVERSAL", "DEEP_DRAWDOWN_WAIT", "RANGE_BOTTOM_REVERSAL", "MASTER_POC_REVERSAL", "RETEST_WAITING_CONFIRMATION", "ROUNDING_BASE_BREAKOUT") and score >= 35 and not phase["mature_markup_block"]
    advanced_retest = structural_base and structural_base.get("state") in ("POC_NECK_RETEST_IN_PROGRESS", "POC_NECK_RETEST_CONFIRMED", "SECOND_LEG_REENTRY")
    tranche_1_trigger = structural_event in ("MASTER_POC_FIRST_TEST", "MASTER_POC_RECLAIM") and phase["momentum_change"] and phase["reaction_candle"] and phase["selling_volume_contracting"] and not advanced_retest and phase["range_position_52w"] < 70
    tranche_2_trigger = any(trigger in triggers for trigger in ("NECK_BREAKOUT", "ROUNDING_NECK_BREAKOUT")) and phase["momentum_change"]
    tranche_3_trigger = any(trigger in triggers for trigger in ("NECK_RETEST", "POC_NECK_RETEST_CONFIRMED", "SECOND_LEG_REENTRY")) and phase["momentum_change"]
    tranche_1_ready = strategy_eligible and tranche_1_trigger
    tranche_2_ready = strategy_eligible and tranche_2_trigger
    tranche_3_ready = strategy_eligible and tranche_3_trigger
    planned_tranche_pct = 40 if tranche_3_ready else 35 if tranche_2_ready else 25 if tranche_1_ready else 0
    entry_trigger = "RETEST" if tranche_3_ready else "BREAKOUT" if tranche_2_ready else "MASTER_POC_REACTION" if tranche_1_ready else None
    mtf_buy_allowed = bool(
        mtf_plan["entry_plan"].get("order_action") == "BUY_ALLOWED"
        and weekly_plan_qualified
        and strategy_eligible
    )
    trade_ready = bool((tranche_1_ready or tranche_2_ready or tranche_3_ready or mtf_buy_allowed) and strategy_eligible and not blocking_phase)
    if not trade_ready and mtf_plan["entry_plan"].get("order_action") == "BUY_ALLOWED":
        mtf_plan["entry_plan"]["order_action"] = "WAIT"
        mtf_plan["entry_plan"]["status"] = "BLOCKED"
    waiting_state = "WAITING_MASTER_POC" if phase["falling_knife_block"] and phase["waiting_master_poc"] else "FALLING_KNIFE_WAIT" if phase["falling_knife_block"] else "WAITING_REACTION_SWING" if phase["retest_in_progress_block"] else "DEEP_REVERSAL_WAITING_TRIGGER" if phase["deep_drawdown"] and not trade_ready else None
    rejection_reasons = list(dict.fromkeys(data_rejections + strategy_rejections))
    historical_cycle = None
    current_management_signal = None
    if speculative_setup:
        historical_cycle = {
            "setup_type": "SPECULATIVE_VOLUME_POCKET",
            "state": speculative_setup.get("state"),
            "breakout_date": speculative_setup.get("breakout_date"),
            "breakout_age_days": speculative_setup.get("breakout_age_days"),
            "first_target": speculative_setup.get("first_hvn_target"),
            "historical_partial_would_have_triggered": speculative_setup.get("target_reached", False),
            "historical_runner_exit_would_have_triggered": speculative_setup.get("returned_below_neck", False),
        }
        active_cycle = speculative_setup.get("breakout_age_days", 999) <= 20 and phase.get("deep_drawdown") and not phase.get("new_weekly_low") and not phase.get("mature_markup_block")
        if active_cycle:
            current_management_signal = {
                "signal": "TAKE_PARTIAL" if speculative_setup.get("target_reached") and not speculative_setup.get("returned_below_neck") else "EXIT_RUNNER" if speculative_setup.get("returned_below_neck") else "HOLD",
                "first_target": speculative_setup.get("first_hvn_target"),
                "suggested_partial_pct": 30 if speculative_setup.get("target_reached") else 0,
                "stop_reference": speculative_setup.get("neck_low"),
                "requires_position_setup_match": True,
            }
    rebound = _rebound_quality(data, profiles, bottom, phase, atr)
    if rebound["quality"] == "STRONG":
        score = min(100, score + 18)
    elif rebound["quality"] == "GOOD":
        score = min(100, score + 10)

    try:
        from app.services.chart_print import read_chart_structure
        chart = read_chart_structure(data)
    except Exception:
        chart = {}
    tree_side = (chart.get("volume_tree") or {}).get("side")
    pattern = chart.get("head_shoulders") or {}
    if pattern.get("pattern") == "HS" and pattern.get("broken"):
        strategy_rejections.append("HEAD_AND_SHOULDERS")
        strategy_eligible = False
        trade_ready = False
        plan = mtf_plan["entry_plan"]
        if plan.get("status") in ("ARMED", "TRIGGERED", "CONFIRMED_4H", "CONFIRMED_DAILY", "WAIT_RETEST"):
            plan["status"] = "BLOCKED"
            plan["order_action"] = "WAIT"
            plan["weekly_plan_qualified"] = False
    try:
        decline = _decline_reversal(data, atr)
    except Exception:
        decline = {"ready": False, "missing": ["DECLINE_UNREADABLE"]}
    if not decline.get("ready"):
        for reason in decline.get("missing") or ["DECLINE_SEQUENCE"]:
            if reason not in strategy_rejections:
                strategy_rejections.append(reason)
        strategy_eligible = False
        trade_ready = False
        plan = mtf_plan["entry_plan"]
        if plan.get("status") in ("ARMED", "TRIGGERED", "CONFIRMED_4H", "CONFIRMED_DAILY", "WAIT_RETEST"):
            plan["status"] = "DETECTED"
            plan["order_action"] = "WAIT"
            plan["weekly_plan_qualified"] = False
    elif bars_4h is not None and len(bars_4h) >= 8:
        # Daily already broke. 4h only times the entry: do not buy if it fell back under the shelf.
        shelf = _safe_float(decline.get("shelf"))
        last_4h = _safe_float(bars_4h["Close"].iloc[-1])
        held_4h = shelf > 0 and last_4h >= shelf * 0.99
        timing = "HELD" if held_4h else "UNDER_SHELF"
        decline["timing_4h"] = timing
        mtf_plan["entry_plan"]["timing_4h"] = timing
        if not held_4h:
            trade_ready = False
            plan = mtf_plan["entry_plan"]
            plan["order_action"] = "WAIT"
            if plan.get("status") in ("ARMED", "TRIGGERED", "CONFIRMED_4H", "CONFIRMED_DAILY", "WAIT_RETEST"):
                plan["status"] = "WAIT_4H"
            if "TIMING_4H_UNDER_SHELF" not in strategy_rejections:
                strategy_rejections.append("TIMING_4H_UNDER_SHELF")
    else:
        decline["timing_4h"] = "DAILY_ONLY"
        mtf_plan["entry_plan"]["timing_4h"] = "DAILY_ONLY"
    if pattern.get("pattern") == "IHS" and pattern.get("broken") and decline.get("ready"):
        score = min(100, score + 12)
        triggers.append("INVERSE_HEAD_SHOULDERS")
    if (chart.get("compression") or {}).get("state") == "COMPRESSED":
        score = min(100, score + 8)
        triggers.append("GEOMETRIC_COMPRESSION")
    if tree_side == "LONG":
        score = min(100, score + 8)
        triggers.append("VOLUME_TREE_BELOW")
    rejection_reasons = list(dict.fromkeys(data_rejections + strategy_rejections))

    return _native({
        "status": "OK", "version": "max_structure_v1_7_0", "bars_analyzed": len(data), "price": round(price, 2), "atr14": round(atr, 4), "atr14_pct": round(atr / price * 100, 2) if price > 0 else 0,
        "data_quality": quality, "profiles": profiles, "structural_profiles": structural, "master_poc": structural[0] if structural else None,
        "active_structural_profile": active_structural_profile, "active_structural_event": structural_event, "strategy_type": strategy_type,
        "market_phase": phase, "waiting_state": waiting_state, "active_base": active_base, "structural_base": structural_base,
        "speculative_setup": speculative_setup, "historical_cycle": historical_cycle, "current_management_signal": current_management_signal,
        "weekly_context": mtf_plan["weekly_context"], "daily_confirmation": mtf_plan["daily_confirmation"],
        "execution_4h": mtf_plan["execution_4h"], "entry_plan": mtf_plan["entry_plan"],
        "compression": compression, "bottom": bottom, "chart_structure": chart, "decline_reversal": decline, "triggers": triggers, "cycle_gate": cycle_gate,
        "data_rejection_reasons": data_rejections, "strategy_rejection_reasons": strategy_rejections, "rejection_reasons": rejection_reasons,
        "rebound_quality": rebound,
        "max_score": round(min(100, score), 1), "data_eligible": data_eligible, "strategy_eligible": strategy_eligible, "watch_ready": watch_ready,
        "tranche_1_ready": tranche_1_ready, "tranche_2_ready": tranche_2_ready, "tranche_3_ready": tranche_3_ready,
        "planned_tranche_pct": planned_tranche_pct, "entry_trigger": entry_trigger, "trade_ready": trade_ready,
        "live_eligible": strategy_eligible, "live_entry_enabled": True,
    })
