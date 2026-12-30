"""
Backtesting Engine v2.0 — Simula strategia SwingLab COMPLETA.
Include: APM Adaptive Targets, Scale-Out multi-target, Break-even SL,
Trailing stops, gestione posizioni realistica.
"""

import asyncio
import numpy as np
from array import array
from datetime import datetime
from app.db.mongodb import get_db

_USE_MTF_BT = True

# 🆕 Sector Bottom Detector — soglie (% titoli sopra 200SMA) + peso (rend. 5Y post-bottom)
SECTOR_BOTTOM_CFG = {
    "XLE":  {"threshold": 1,  "weight": 13.63},
    "XLC":  {"threshold": 5,  "weight": 18.58},
    "XLI":  {"threshold": 5,  "weight": 18.58},
    "XLU":  {"threshold": 5,  "weight": 10.0},
    "XLF":  {"threshold": 6,  "weight": 15.44},
    "XLK":  {"threshold": 6,  "weight": 17.56},
    "XLRE": {"threshold": 8,  "weight": 8.81},
    "XLY":  {"threshold": 8,  "weight": 23.22},
    "XLB":  {"threshold": 10, "weight": 12.82},
    "XLP":  {"threshold": 11, "weight": 10.94},
    "XLV":  {"threshold": 11, "weight": 16.27},
}


def _spy_drawdown_at(spy_closes_upto):
    """Drawdown % di SPY dal massimo, dato l'array di chiusure fino alla data."""
    if len(spy_closes_upto) < 20:
        return 0.0
    peak = max(spy_closes_upto)
    current = spy_closes_upto[-1]
    return (current - peak) / peak * 100 if peak > 0 else 0.0


def _crash_level_from_dd(dd_pct):
    """Livello crash da drawdown SPY (soglie Rea validate)."""
    dd = abs(dd_pct)
    if dd >= 30:
        return "DEPLOY_MAX"
    elif dd >= 20:
        return "DEPLOY"
    elif dd >= 10:
        return "WATCH"
    return "NORMAL"


def _sectors_in_bottom_at(ticker_bars, ticker_to_sector, date_idx_map, date):
    """
    Per una data storica, calcola quali settori sono in capitolazione:
    % titoli del settore sopra la propria 200SMA < soglia settore.
    Ritorna dict {sector: weight} dei settori in bottom.
    """
    counts = {}   # sector -> [above, total]
    for ticker, sec in ticker_to_sector.items():
        if sec not in SECTOR_BOTTOM_CFG:
            continue
        idx = date_idx_map.get(ticker, {}).get(date)
        if idx is None or idx < 100:
            continue
        bars = ticker_bars[ticker]
        window = bars[max(0, idx - 199):idx + 1]
        closes = [b["c"] for b in window if b.get("c")]
        if len(closes) < 100:
            continue
        sma = sum(closes) / len(closes)
        c = counts.setdefault(sec, [0, 0])
        c[1] += 1
        if closes[-1] > sma:
            c[0] += 1

    bottom = {}
    for sec, (above, total) in counts.items():
        if total == 0:
            continue
        pct_above = above / total * 100
        if pct_above < SECTOR_BOTTOM_CFG[sec]["threshold"]:
            bottom[sec] = SECTOR_BOTTOM_CFG[sec]["weight"]
    return bottom


def _sector_rotation_at(ticker_bars, sector_etf_map, date_idx_map, date):
    """
    Rotazione settoriale a una data storica (metodo Rea):
    Ann3M vs Ann6M (accelerazione) + compressione 20d.
    Ritorna dict {sector: rotation_signal}.
    """
    signals = {}
    for sec, etf in sector_etf_map.items():
        bars = ticker_bars.get(etf, [])
        idx = date_idx_map.get(etf, {}).get(date)
        if idx is None or idx < 126:
            continue
        closes = [b["c"] for b in bars[:idx + 1]]
        c_now = closes[-1]
        r3 = c_now / closes[-63] - 1 if len(closes) >= 63 else 0
        r6 = c_now / closes[-126] - 1 if len(closes) >= 126 else r3
        ann3 = ((1 + r3) ** (252/63) - 1) * 100 if r3 > -1 else 0
        ann6 = ((1 + r6) ** (252/126) - 1) * 100 if r6 > -1 else 0
        accel = ann3 - ann6
        last20 = closes[-20:]
        mean20 = sum(last20) / len(last20)
        compr = (max(last20) - min(last20)) / mean20 if mean20 > 0 else 0.5

        if accel > 5 and compr < 0.07:
            signals[sec] = "EXPLOSIVE"
        elif accel > 5:
            signals[sec] = "ROTATING_IN"
        elif accel < -8:
            signals[sec] = "ROTATING_OUT"
        else:
            signals[sec] = "NEUTRAL"
    return signals


def _sector_intelligence_at(ticker_bars, sector_etf_map, date_idx_map, date, days=63):
    spy_bars = ticker_bars.get("SPY", [])
    spy_idx = date_idx_map.get("SPY", {}).get(date)
    if spy_idx is None or spy_idx < 1:
        return {}
    spy_by_date = {bar["date"]: bar["c"] for bar in spy_bars[:spy_idx + 1] if bar.get("c")}
    dates_window = sorted(spy_by_date.keys())[-days:]
    rows = []
    for sector, etf in sector_etf_map.items():
        bars = ticker_bars.get(etf, [])
        idx = date_idx_map.get(etf, {}).get(date)
        if idx is None or idx < 1:
            continue
        sector_by_date = {bar["date"]: bar["c"] for bar in bars[:idx + 1] if bar.get("c")}
        dates = [item for item in dates_window if item in sector_by_date and spy_by_date.get(item, 0) > 0]
        if len(dates) < 2:
            continue
        first_ratio = sector_by_date[dates[0]] / spy_by_date[dates[0]]
        if first_ratio <= 0:
            continue
        values = [(sector_by_date[item] / spy_by_date[item]) / first_ratio * 100 for item in dates]
        rows.append({"code": sector, "relative_return_pct": values[-1] - 100, "acceleration_20d": values[-1] - values[max(0, len(values) - 21)]})
    rows.sort(key=lambda item: item["relative_return_pct"], reverse=True)
    total = len(rows)
    result = {}
    for index, row in enumerate(rows):
        rank = index + 1
        adjustment = 0.0
        if rank <= 3 and row["relative_return_pct"] > 0:
            adjustment += 5.0
        elif rank >= max(7, total - 4) and row["relative_return_pct"] < 0:
            adjustment -= 3.0
        if row["acceleration_20d"] > 0:
            adjustment += 2.0
        elif row["acceleration_20d"] <= -3:
            adjustment -= 2.0
        result[row["code"]] = {"rank": rank, "relative_return_pct": round(row["relative_return_pct"], 2), "acceleration_20d": round(row["acceleration_20d"], 2), "adjustment": round(max(-5.0, min(7.0, adjustment)), 1)}
    return result

def _calc_rsi(prices, period=14):
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def _calc_ema(prices, period):
    if len(prices) < period:
        return prices[-1] if len(prices) else 0
    k = 2 / (period + 1)
    ema = np.mean(prices[:period])
    for p in prices[period:]:
        ema = p * k + ema * (1 - k)
    return ema


def _max_structure_targets(bars, entry):
    """Target sul weekly: POC, gap e swing della candela settimanale, dal più vicino.
    Un livello sotto il 4% non è un target weekly, è rumore daily. Si salta."""
    from app.services.structure_targets import structural_ladder, _bars, _weekly
    if not bars or entry <= 0:
        return None
    weekly = _weekly(_bars(bars))
    if len(weekly) < 30:
        return None
    ladder = structural_ladder(weekly, entry, entry)
    if ladder.get("source") != "structure":
        return None

    def pct(slot):
        price = (slot or {}).get("price") or 0
        if price <= entry:
            return None
        distance = round((price / entry - 1) * 100, 2)
        if distance < 4.0:
            return None
        return distance

    slots = [pct(ladder.get(key)) for key in ("t1", "t2", "t3")]
    far = [value for value in slots if value]
    if not far:
        return None
    ath = max((row.get("h") or 0) for row in weekly)
    moon = round((ath / entry - 1) * 100, 2) if ath > entry else None
    if moon is not None and moon <= far[-1]:
        moon = None
    return {
        "t1_pct": far[0],
        "t2_pct": far[1] if len(far) > 1 else None,
        "t3_pct": far[2] if len(far) > 2 else None,
        "moon_pct": moon,
        "source": "weekly",
    }



def _sector_breakdown(trades, ticker_to_sector, ticker_bars, backtest_dates):
    """Where the book made money, and where each sector ETF went."""
    books = {}
    for trade in trades:
        ticker = trade.get("ticker")
        sector = ticker_to_sector.get(ticker) or "n/d"
        book = books.setdefault(sector, {"sector": sector, "pnl": 0.0, "trades": 0, "wins": 0})
        pnl = trade.get("pnl_dollar") or 0
        book["pnl"] += pnl
        book["trades"] += 1
        if pnl > 0:
            book["wins"] += 1
    market = {}
    if backtest_dates:
        start, end = backtest_dates[0], backtest_dates[-1]
        for sector, bars in ticker_bars.items():
            if sector not in ticker_to_sector.values() and sector not in ("XLK", "XLF", "XLV", "XLI", "XLY", "XLP", "XLE", "XLU", "XLB", "XLRE", "XLC"):
                continue
            ordered = [bar for bar in bars if start <= bar.get("date", "") <= end and bar.get("c")]
            if len(ordered) < 2:
                continue
            market[sector] = round((ordered[-1]["c"] / ordered[0]["c"] - 1) * 100, 2)
    rows = []
    for sector, book in books.items():
        rows.append({
            "sector": sector,
            "pnl": round(book["pnl"], 2),
            "trades": book["trades"],
            "win_rate": round(book["wins"] / book["trades"] * 100, 1) if book["trades"] else 0,
            "market_pct": market.get(sector),
        })
    rows.sort(key=lambda row: row["pnl"], reverse=True)
    return rows



def _sector_study(ticker_bars, ticker_to_sector, date_idx_map, backtest_dates, trades):
    """Studio, non filtro: bottom di settore, aziende all'inferno, RSP contro SPY."""
    sample = backtest_dates[::5] or backtest_dates
    bottom_days = {}
    for date in sample:
        for sector in _sectors_in_bottom_at(ticker_bars, ticker_to_sector, date_idx_map, date):
            bottom_days[sector] = bottom_days.get(sector, 0) + 1
    hell = {}
    for ticker, sector in ticker_to_sector.items():
        bars = ticker_bars.get(ticker) or []
        window = [bar for bar in bars if backtest_dates and backtest_dates[0] <= bar.get("date", "") <= backtest_dates[-1]]
        peak = 0
        worst = 0
        for bar in window:
            high = bar.get("h") or 0
            low = bar.get("l") or 0
            peak = max(peak, high)
            if peak:
                worst = min(worst, (low / peak - 1) * 100)
        book = hell.setdefault(sector, {"names": 0, "dd20": 0, "dd30": 0, "dd40": 0, "worst": 0})
        book["names"] += 1
        if worst <= -20:
            book["dd20"] += 1
        if worst <= -30:
            book["dd30"] += 1
        if worst <= -40:
            book["dd40"] += 1
        book["worst"] = min(book["worst"], worst)
    pnl = {}
    for trade in trades:
        sector = ticker_to_sector.get(trade.get("ticker")) or ""
        if not sector:
            continue
        book = pnl.setdefault(sector, {"pnl": 0.0, "trades": 0})
        book["pnl"] += trade.get("pnl_dollar") or 0
        book["trades"] += 1
    rows = []
    for sector in SECTOR_BOTTOM_CFG:
        rows.append({
            "sector": sector,
            "bottom_weeks": bottom_days.get(sector, 0),
            "names": (hell.get(sector) or {}).get("names", 0),
            "dd20": (hell.get(sector) or {}).get("dd20", 0),
            "dd30": (hell.get(sector) or {}).get("dd30", 0),
            "dd40": (hell.get(sector) or {}).get("dd40", 0),
            "hell": (hell.get(sector) or {}).get("dd40", 0),
            "worst_dd": round((hell.get(sector) or {}).get("worst", 0), 1),
            "pnl": round((pnl.get(sector) or {}).get("pnl", 0), 2),
            "trades": (pnl.get(sector) or {}).get("trades", 0),
        })
    rows.sort(key=lambda row: row["bottom_weeks"], reverse=True)

    def move(ticker):
        bars = [bar for bar in (ticker_bars.get(ticker) or []) if backtest_dates and backtest_dates[0] <= bar.get("date", "") <= backtest_dates[-1] and bar.get("c")]
        if len(bars) < 2:
            return None
        return round((bars[-1]["c"] / bars[0]["c"] - 1) * 100, 2)

    return {
        "sectors": rows,
        "spy_pct": move("SPY"),
        "qqq_pct": move("QQQ"),
        "rsp_pct": move("RSP"),
        "note": "RSP sopra SPY: corrono le aziende medie, non solo le tech. SPY sopra RSP: rialzo stretto, lo fanno i giganti.",
    }



def _lead_on(ticker_bars, date_idx_map, date):
    """Rialzo stretto: SPY batte l'equal weight. Altrimenti il libro sta fermo."""
    spy = ticker_bars.get("SPY") or []
    rsp = ticker_bars.get("RSP") or []
    si = date_idx_map.get("SPY", {}).get(date)
    ri = date_idx_map.get("RSP", {}).get(date)
    if si is None or ri is None or si < 60 or ri < 60:
        return False
    return spy[si]["c"] / spy[si - 60]["c"] > rsp[ri]["c"] / rsp[ri - 60]["c"]


def _lead_signal(series, idx, qqq_series, qqq_idx):
    """Leader: vicino ai massimi, sopra le medie, più forte di QQQ."""
    if idx < 120 or qqq_idx is None or qqq_idx < 60:
        return None
    closes = series["c"]
    price = closes[idx]
    if price <= 0:
        return None
    high = max(series["h"][idx - 120:idx + 1])
    if price < high * 0.92:
        return None
    ema20 = series["ema20"][idx]
    ema50 = series["ema50"][idx]
    if not (price > ema20 > ema50):
        return None
    qqq = qqq_series["c"]
    stock_move = price / closes[idx - 60] - 1
    qqq_move = qqq[qqq_idx] / qqq[qqq_idx - 60] - 1
    if stock_move <= qqq_move:
        return None
    stop = min(ema50, price * 0.92)
    return {"score": round((stock_move - qqq_move) * 100, 2), "entry": price, "stop": stop}



def _sectors_capitulating(ticker_bars, ticker_to_sector, date_idx_map, date, level=-20.0, share=0.4):
    """Settori dove, oggi, almeno il 40% dei nomi è sotto il -20% dal massimo visto fino a oggi."""
    counts = {}
    for ticker, sector in ticker_to_sector.items():
        if sector not in SECTOR_BOTTOM_CFG:
            continue
        idx = date_idx_map.get(ticker, {}).get(date)
        if idx is None or idx < 60:
            continue
        bars = ticker_bars.get(ticker) or []
        seen = bars[:idx + 1]
        peak = max((bar.get("h") or 0) for bar in seen) if seen else 0
        close = bars[idx].get("c") or 0
        if peak <= 0 or close <= 0:
            continue
        book = counts.setdefault(sector, [0, 0])
        book[1] += 1
        if (close / peak - 1) * 100 <= level:
            book[0] += 1
    return {sector for sector, (hit, total) in counts.items() if total >= 8 and hit / total >= share}


def _weekly_trend_bt(bars_slice):
    """MTF Light per backtest: raggruppa le daily in settimane (blocchi di 5)."""
    if len(bars_slice) < 60:
        return "UNKNOWN", "flat"
    closes = [b["c"] for b in bars_slice]
    # Weekly = ogni 5 barre daily, prendo l'ultima chiusura
    weekly = closes[4::5]
    if len(weekly) < 12:
        return "UNKNOWN", "flat"
    wprice = weekly[-1]
    wema10 = _calc_ema(weekly, 10)
    wema20 = _calc_ema(weekly, 20)
    wema50 = _calc_ema(weekly, min(50, len(weekly)))
    # Slope EMA20 sulle ultime 4 settimane
    wema20_prev = _calc_ema(weekly[:-4], 20) if len(weekly) > 24 else wema20
    if wema20 > wema20_prev * 1.005:
        slope = "rising"
    elif wema20 < wema20_prev * 0.995:
        slope = "falling"
    else:
        slope = "flat"
    if wprice > wema10 > wema20 > wema50 and wema50 > 0:
        trend = "BULL"
    elif wprice > wema20 > wema50 and wema50 > 0:
        trend = "BULL"
    elif wprice > wema50 and wema50 > 0:
        trend = "NEUTRAL"
    elif wprice > wema20:
        trend = "NEUTRAL"
    else:
        trend = "BEAR"
    return trend, slope


def _confluence_and_target(bars_slice, use_mtf=True, use_momentum=True):
    """
    Calcola confluence + target dinamico (come Alpha reale).
    Ritorna: (confluence, target_price, stop_price, setup_type)
    """
    if len(bars_slice) < 50:
        return 0, 0, 0, "none"

    closes = [b["c"] for b in bars_slice]
    highs = [b["h"] for b in bars_slice]
    lows = [b["l"] for b in bars_slice]
    volumes = [b["v"] for b in bars_slice]

    price = closes[-1]
    rsi = _calc_rsi(closes)
    ema10 = _calc_ema(closes, 10)
    ema20 = _calc_ema(closes, 20)
    ema50 = _calc_ema(closes, 50)

    avg_vol = np.mean(volumes[-20:])
    rel_vol = volumes[-1] / avg_vol if avg_vol > 0 else 1
    ret_20d = ((price - closes[-21]) / closes[-21] * 100) if len(closes) >= 21 else 0

    # ATR per volatility-aware targets
    atr_period = 14
    trs = []
    for i in range(max(1, len(bars_slice) - atr_period), len(bars_slice)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i-1]),
            abs(lows[i] - closes[i-1]),
        )
        trs.append(tr)
    atr = np.mean(trs) if trs else price * 0.02
    atr_pct = (atr / price * 100) if price > 0 else 2.0

    # Confluence score
    score = 0
    if price > ema10 > ema20 > ema50:
        score += 25
    elif price > ema20 > ema50:
        score += 15
    elif price > ema50:
        score += 5
    if 40 <= rsi <= 60:
        score += 20
    elif 30 <= rsi < 40:
        score += 12
    elif rsi < 30:
        score += 8
    if ret_20d > 5:
        score += 15
    elif ret_20d > 0:
        score += 8
    if rel_vol >= 1.5:
        score += 15
    elif rel_vol >= 1.0:
        score += 8
    if closes[-1] > closes[-5]:
        score += 10

    # 🆕 MTF Weekly Alignment (proporzionale al peso live: ~11% del totale)
    wtrend, wslope = _weekly_trend_bt(bars_slice) if use_mtf else ("UNKNOWN", "flat")
    if wtrend == "BULL" and wslope == "rising":
        score += 12
    elif wtrend == "BULL":
        score += 7
    elif wtrend == "NEUTRAL":
        score += 2
    elif wtrend == "BEAR":
        score -= 10

    # 🎢 MOMENTUM FACTOR — premia i titoli in forte trend (per battere SPY nei bull)
    if use_momentum:
        # 1. RSI forte sostenuto (55-70 = trend sano, non ipercomprato)
        if 55 <= rsi <= 70:
            score += 10
        elif 70 < rsi <= 78:
            score += 5  # ancora forte ma inizia a scaldarsi
        # 2. Accelerazione: ret_20d robusto
        if ret_20d > 10:
            score += 10
        elif ret_20d > 5:
            score += 5
        # 3. Vicino ai massimi = forza relativa (proxy 52w high)
        high_all = max(highs) if highs else price
        pfh = (price - high_all) / high_all * 100 if high_all > 0 else -50
        if pfh > -3:
            score += 8   # a ridosso dei massimi
        elif pfh > -8:
            score += 4

    score = max(0, min(score, 100))

    # Setup type
    if price > ema10 > ema20 > ema50:
        setup = "breakout"
    elif abs(price - ema20) / price < 0.02:
        setup = "ema_bounce"
    elif rsi < 40:
        setup = "pullback_to_poc"
    else:
        setup = "neutral"

    # 🎯 Target dinamico basato su ATR + setup (come Alpha reale)
    # Volatile (ATR alto) → target largo. Stabile → target stretto.
    target_multiplier = {
        "breakout": 4.0,
        "ema_bounce": 3.0,
        "pullback_to_poc": 3.5,
        "neutral": 3.0,
    }.get(setup, 3.0)

    target_distance_pct = min(40, max(4, atr_pct * target_multiplier))
    sl_distance_pct = min(12, max(3, atr_pct * 1.5))

    target_price = price * (1 + target_distance_pct / 100)
    stop_price = price * (1 - sl_distance_pct / 100)

    return score, target_price, stop_price, setup



def _cash_tape_bias(ticker_bars, date_idx_map, date):
    """Point-in-time volume read. Same score as live, on cash bars only."""
    from app.services.chart_print import volume_story
    weights = {"SPY": 1.0, "QQQ": 1.0, "IWM": 0.7, "RSP": 0.5}
    signed = []
    weight_sum = 0.0
    for symbol, weight in weights.items():
        bars = ticker_bars.get(symbol) or []
        idx = (date_idx_map.get(symbol) or {}).get(date)
        if idx is None or idx < 40:
            continue
        story = volume_story(bars[max(0, idx - 159):idx + 1])
        levels = story.get("levels") or {}
        price = story.get("price")
        discesa = (levels.get("discesa") or {}).get("price")
        vah = (levels.get("vah") or {}).get("price")
        val = (levels.get("val") or {}).get("price")
        recente = (levels.get("recente") or {}).get("price")
        maestro = (levels.get("maestro") or {}).get("price")
        if not price or not discesa:
            continue
        if price > (vah or 0):
            score = 1.0
        elif val and price < val:
            score = -1.0
        elif price >= discesa:
            score = 0.45
        else:
            score = -0.45
        if recente and maestro:
            shift = (recente - maestro) / maestro
            score += 0.25 if shift > 0.01 else (-0.25 if shift < -0.01 else 0.0)
        score = max(-1.0, min(1.0, score))
        signed.append(score * weight)
        weight_sum += weight
    if not weight_sum:
        return 0.0
    return round(sum(signed) / weight_sum, 3)


def _historical_regime_multiplier(spy_closes):
    if len(spy_closes) < 50:
        return 0.60, "NEUTRAL"
    price = spy_closes[-1]
    ema20 = _calc_ema(spy_closes, 20)
    ema50 = _calc_ema(spy_closes, 50)
    drawdown = _spy_drawdown_at(spy_closes)
    if drawdown <= -20 or price < ema50 * 0.92:
        return 0.20, "CRASH"
    if drawdown <= -8 or price < ema50:
        return 0.30, "BEAR"
    if price > ema20 > ema50:
        return 1.00, "BULL"
    return 0.60, "NEUTRAL"


def _dps_multiplier_bt(risk_reward, confluence, params):
    rr_ideal = params.get("dps_rr_ideal", 2.5)
    conf_ideal = params.get("dps_conf_ideal", 55.0)
    ml_ideal = params.get("dps_ml_ideal", 75.0)
    max_mult = params.get("dps_max_multiplier", 1.6)
    min_mult = params.get("dps_min_multiplier", 0.5)
    aggressiveness = params.get("dps_aggressiveness", 1.3)
    rr_ratio = risk_reward / rr_ideal if rr_ideal > 0 else 1.0
    rr_mult = max(0.5, min(1.4, 0.4 + rr_ratio * 0.6))
    ml_score = 50.0
    ml_ratio = ml_score / ml_ideal if ml_ideal > 0 else 1.0
    ml_mult = max(0.7, min(1.3, 0.5 + ml_ratio * 0.5))
    conf_ratio = confluence / conf_ideal if conf_ideal > 0 else 1.0
    conf_mult = max(0.7, min(1.3, 0.5 + conf_ratio * 0.5))
    combined = rr_mult * ml_mult * conf_mult
    combined = 1.0 + (combined - 1.0) * aggressiveness
    return round(max(min_mult, min(max_mult, combined)), 3)


def _kelly_multiplier_bt(closed_positions, params):
    min_trades = int(params.get("kelly_min_trades", 20))
    history = closed_positions[-100:]
    if len(history) < min_trades:
        return 1.0
    wins = [p for p in history if p > 0]
    losses = [p for p in history if p <= 0]
    if not wins or not losses:
        return 1.0
    win_rate = len(wins) / len(history)
    loss_rate = 1 - win_rate
    avg_win = sum(wins) / len(wins)
    avg_loss = abs(sum(losses) / len(losses))
    if avg_win <= 0 or avg_loss <= 0:
        return 1.0
    kelly_pct = (win_rate * avg_win - loss_rate * avg_loss) / avg_win
    fractional = max(0, kelly_pct * params.get("kelly_fractional_factor", 0.25))
    if fractional <= 0:
        return 0.5
    if fractional < 0.05:
        return round(0.5 + fractional / 0.05 * 0.5, 3)
    if fractional < 0.15:
        return round(1.0 + (fractional - 0.05) / 0.10 * 0.5, 3)
    return 1.5



def _hmm_multiplier_bt(ticker_bars, date_idx_map, date):
    """Multi-asset HMM size multiplier at a past date. Soft, never a block."""
    try:
        from app.ml.regime_hmm import fit_multi, ASSETS
        series = {}
        for ticker in ASSETS:
            bars = ticker_bars.get(ticker)
            if not bars:
                continue
            idx = date_idx_map.get(ticker, {}).get(date)
            if idx is None or idx < 60:
                continue
            window = bars[max(0, idx - 250):idx + 1]
            series[ticker] = {
                "closes": [b.get("c") for b in window],
                "highs": [b.get("h") for b in window],
                "lows": [b.get("l") for b in window],
            }
        result = fit_multi(series)
        return float(result.get("multiplier", 1.0))
    except Exception:
        return 1.0


def _apm_exit_proxy(bars_slice, entry_price):
    if len(bars_slice) < 50:
        return False, 0
    closes = [b["c"] for b in bars_slice]
    price = closes[-1]
    ema20 = _calc_ema(closes, 20)
    ema50 = _calc_ema(closes, 50)
    rsi = _calc_rsi(closes)
    ret20 = (price / closes[-21] - 1) * 100 if len(closes) >= 21 else 0
    weekly, slope = _weekly_trend_bt(bars_slice)
    negative = 0
    negative += price < ema20
    negative += price < ema50
    negative += rsi < 38
    negative += ret20 < -5
    negative += weekly == "BEAR"
    negative += slope == "falling"
    pnl_pct = (price - entry_price) / entry_price * 100 if entry_price > 0 else 0
    return negative >= 3 and pnl_pct < 3, int(negative)


def _trend_leadership_signal(bars_slice, spy_closes_upto, weekly_trend, params):
    if len(bars_slice) < 130 or len(spy_closes_upto) < 130:
        return None
    if weekly_trend != "BULL":
        return None
    closes = [b["c"] for b in bars_slice[-260:]]
    highs = [b["h"] for b in bars_slice[-260:]]
    lows = [b["l"] for b in bars_slice[-260:]]
    price = closes[-1]
    if price <= 0:
        return None
    ema20 = _calc_ema(closes[-120:], 20)
    ema50 = _calc_ema(closes[-120:], 50)
    if not (price > ema20 > ema50):
        return None
    pct_from_high = (price / max(highs) - 1) * 100
    if pct_from_high < -params["max_from_high_pct"]:
        return None
    rsi = _calc_rsi(closes)
    if rsi > params["max_rsi"]:
        return None
    day_change = (price / closes[-2] - 1) * 100 if closes[-2] else 0
    if day_change > params["max_day_change_pct"]:
        return None
    trs = [
        max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        for i in range(len(closes) - 14, len(closes))
    ]
    atr = float(np.mean(trs)) if trs else price * 0.02
    atr_pct = atr / price * 100
    if (price - ema20) > params["max_atr_above_ema20"] * atr:
        return None
    lookback = params["rs_lookback"]
    stock_ret = price / closes[-(lookback + 1)] - 1
    spy_ret = spy_closes_upto[-1] / spy_closes_upto[-(lookback + 1)] - 1
    rs_excess = (stock_ret - spy_ret) * 100
    if rs_excess <= params["min_rs_excess_pct"]:
        return None
    stop_distance_pct = min(12.0, max(3.0, max(atr_pct * 2.0, (price - ema50) / price * 100)))
    target_distance_pct = min(40.0, max(8.0, atr_pct * 4.0))
    return {
        "score": round(rs_excess, 2),
        "entry_price": price,
        "target_price": price * (1 + target_distance_pct / 100),
        "stop_price": price * (1 - stop_distance_pct / 100),
        "rsi": rsi,
        "pct_from_high": round(pct_from_high, 2),
    }


def _trend_exit_signal(bars_slice):
    closes = [b["c"] for b in bars_slice[-120:]]
    if len(closes) < 60:
        return False
    return closes[-1] < _calc_ema(closes, 50)


def _prefix_ema(values, period):
    n = len(values)
    out = array("d", [0.0]) * (n + 1)
    for m in range(1, min(period, n + 1)):
        out[m] = values[m - 1]
    if n >= period:
        k = 2 / (period + 1)
        ema = np.mean(values[:period])
        out[period] = ema
        for m in range(period + 1, n + 1):
            ema = values[m - 1] * k + ema * (1 - k)
            out[m] = ema
    return out


def _prefix_max(values):
    out = []
    current = None
    for value in values:
        current = value if current is None or value > current else current
        out.append(current)
    return out


def _build_series(bars):
    closes = [b["c"] for b in bars]
    highs = [b["h"] for b in bars]
    lows = [b["l"] for b in bars]
    volumes = [b["v"] for b in bars]
    weekly = closes[4::5]
    first_idx = {}
    for i, b in enumerate(bars):
        first_idx.setdefault(b["date"], i)
    return {
        "c": closes,
        "h": highs,
        "l": lows,
        "v": volumes,
        "ema10": _prefix_ema(closes, 10),
        "ema20": _prefix_ema(closes, 20),
        "ema50": _prefix_ema(closes, 50),
        "high_max": _prefix_max(highs),
        "weekly": weekly,
        "wema10": _prefix_ema(weekly, 10),
        "wema20": _prefix_ema(weekly, 20),
        "wema50": _prefix_ema(weekly, 50),
        "weekly_cache": {},
        "first_idx": first_idx,
    }


def _fast_weekly_trend(series, idx):
    n = idx + 1
    if n < 60:
        return "UNKNOWN", "flat"
    n_w = len(range(4, n, 5))
    cache = series["weekly_cache"]
    if n_w in cache:
        return cache[n_w]
    if n_w < 12:
        result = ("UNKNOWN", "flat")
        cache[n_w] = result
        return result
    weekly = series["weekly"]
    wprice = weekly[n_w - 1]
    wema10 = series["wema10"][n_w]
    wema20 = series["wema20"][n_w]
    if n_w >= 50:
        wema50 = series["wema50"][n_w]
    else:
        wema50 = _calc_ema(weekly[:n_w], n_w)
    wema20_prev = series["wema20"][n_w - 4] if n_w > 24 else wema20
    if wema20 > wema20_prev * 1.005:
        slope = "rising"
    elif wema20 < wema20_prev * 0.995:
        slope = "falling"
    else:
        slope = "flat"
    if wprice > wema10 > wema20 > wema50 and wema50 > 0:
        trend = "BULL"
    elif wprice > wema20 > wema50 and wema50 > 0:
        trend = "BULL"
    elif wprice > wema50 and wema50 > 0:
        trend = "NEUTRAL"
    elif wprice > wema20:
        trend = "NEUTRAL"
    else:
        trend = "BEAR"
    result = (trend, slope)
    cache[n_w] = result
    return result


def _fast_confluence_and_target(series, idx, use_mtf=True, use_momentum=True):
    """Confluence allineata al live AlphaStrategist (fattori calcolabili dai bar).

    Replica i punti del live per: RSI sweet spot, EMA alignment, relative volume,
    MTF weekly, near 52w high, daily change, MACD. Normalizza su max raw ~10
    (sottoinsieme dei 25 live) così la scala 0-100 è comparabile.
    use_mtf / use_momentum sono ignorati: sempre attivi come in live.
    """
    n = idx + 1
    if n < 50:
        return 0, 0, 0, "none"
    closes = series["c"]
    highs = series["h"]
    lows = series["l"]
    volumes = series["v"]
    price = closes[idx]
    if price <= 0:
        return 0, 0, 0, "none"

    rsi = _calc_rsi(closes[max(0, n - 15):n]) if n >= 15 else 50.0
    ema10 = series["ema10"][n]
    ema20 = series["ema20"][n]
    ema50 = series["ema50"][n]
    avg_vol = np.mean(volumes[max(0, n - 20):n]) if n >= 20 else np.mean(volumes[:n])
    rel_vol = volumes[idx] / avg_vol if avg_vol > 0 else 1.0

    # MACD semplice (12/26/9) sul close
    def _ema_series(vals, period):
        if len(vals) < period:
            return vals[-1] if vals else 0
        k = 2 / (period + 1)
        e = vals[0]
        for v in vals[1:]:
            e = v * k + e * (1 - k)
        return e
    macd_hist = 0.0
    if n >= 35:
        window = closes[max(0, n - 60):n]
        ema12 = _ema_series(window, 12)
        ema26 = _ema_series(window, 26)
        macd_line = ema12 - ema26
        # signal approx
        macd_hist = macd_line  # segno sufficiente per il fattore live

    atr_period = 14
    trs = []
    for i in range(max(1, n - atr_period), n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i-1]),
            abs(lows[i] - closes[i-1]),
        )
        trs.append(tr)
    atr = np.mean(trs) if trs else price * 0.02
    atr_pct = (atr / price * 100) if price > 0 else 2.0

    # --- scoring allineato ai punti live (raw) ---
    raw = 0.0
    # RSI sweet spot (max 1.0)
    if 40 <= rsi <= 60:
        raw += 1.0
    elif 30 <= rsi < 40:
        raw += 0.5
    # EMA alignment (max 1.5)
    if ema50 > 0 and price > ema10 > ema20 > ema50:
        raw += 1.5
    elif ema50 > 0 and price > ema20 > ema50:
        raw += 0.75
    # Relative volume (max 1.0)
    if rel_vol >= 1.5:
        raw += 1.0
    # MTF weekly (max 2.5)
    wtrend, wslope = _fast_weekly_trend(series, idx)
    if wtrend == "BULL" and wslope == "rising":
        raw += 2.5
    elif wtrend == "BULL":
        raw += 1.5
    elif wtrend == "NEUTRAL":
        raw += 0.5
    elif wtrend == "BEAR":
        raw -= 2.0
    # Near 52w high (max 0.5) — usa high_max del series
    hm = series.get("high_max")
    high_all = hm[idx] if hm and 0 <= idx < len(hm) else price
    pfh = (price / high_all - 1) * 100 if high_all > 0 else -50
    if pfh >= -10:
        raw += 0.5
    # Daily change 0..5% (max 0.5)
    if n >= 2 and closes[idx-1] > 0:
        day_chg = (price / closes[idx-1] - 1) * 100
        if 0 < day_chg <= 5:
            raw += 0.5
    # MACD positive (max 1.0)
    if macd_hist > 0:
        raw += 1.0

    # Normalizza su max raw dei fattori presenti (~8.5) → 0-100
    # (live usa 25; qui usiamo il sottoinsieme calcolabile)
    MAX_RAW = 8.5
    score = max(0.0, min(100.0, (raw / MAX_RAW) * 100))

    # Setup type (stesso del precedente, utile per target)
    if price > ema10 > ema20 > ema50:
        setup = "breakout"
    elif abs(price - ema20) / price < 0.02:
        setup = "ema_bounce"
    elif rsi < 40:
        setup = "pullback_to_poc"
    else:
        setup = "neutral"

    target_multiplier = {
        "breakout": 4.0,
        "ema_bounce": 3.0,
        "pullback_to_poc": 3.5,
        "neutral": 3.0,
    }.get(setup, 3.0)
    target_distance_pct = min(40, max(4, atr_pct * target_multiplier))
    sl_distance_pct = min(12, max(3, atr_pct * 1.5))
    target_price = price * (1 + target_distance_pct / 100)
    stop_price = price * (1 - sl_distance_pct / 100)
    return score, target_price, stop_price, setup


def _fast_trend_leadership_signal(series, idx, spy_closes_upto, weekly_trend, params):
    n = idx + 1
    if n < 130 or len(spy_closes_upto) < 130:
        return None
    if weekly_trend != "BULL":
        return None
    start = max(0, n - 260)
    closes = series["c"][start:n]
    highs = series["h"][start:n]
    price = closes[-1]
    if price <= 0:
        return None
    pct_from_high = (price / max(highs) - 1) * 100
    if pct_from_high < -params["max_from_high_pct"]:
        return None
    day_change = (price / closes[-2] - 1) * 100 if closes[-2] else 0
    if day_change > params["max_day_change_pct"]:
        return None
    rsi = _calc_rsi(closes[-15:])
    if rsi > params["max_rsi"]:
        return None
    window = closes[-120:]
    ema20 = _calc_ema(window, 20)
    ema50 = _calc_ema(window, 50)
    if not (price > ema20 > ema50):
        return None
    lows = series["l"][start:n]
    trs = [
        max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        for i in range(len(closes) - 14, len(closes))
    ]
    atr = float(np.mean(trs)) if trs else price * 0.02
    atr_pct = atr / price * 100
    if (price - ema20) > params["max_atr_above_ema20"] * atr:
        return None
    lookback = params["rs_lookback"]
    stock_ret = price / closes[-(lookback + 1)] - 1
    spy_ret = spy_closes_upto[-1] / spy_closes_upto[-(lookback + 1)] - 1
    rs_excess = (stock_ret - spy_ret) * 100
    if rs_excess <= params["min_rs_excess_pct"]:
        return None
    stop_distance_pct = min(12.0, max(3.0, max(atr_pct * 2.0, (price - ema50) / price * 100)))
    target_distance_pct = min(40.0, max(8.0, atr_pct * 4.0))
    return {
        "score": round(rs_excess, 2),
        "entry_price": price,
        "target_price": price * (1 + target_distance_pct / 100),
        "stop_price": price * (1 - stop_distance_pct / 100),
        "rsi": rsi,
        "pct_from_high": round(pct_from_high, 2),
    }


def _bar_on(ticker_series, ticker_bars, ticker, date):
    series = ticker_series.get(ticker)
    if series is None:
        return None
    i = series["first_idx"].get(date)
    return ticker_bars[ticker][i] if i is not None else None


def _calc_metrics(equity_curve, trades):
    if len(equity_curve) < 2:
        return {}
    equities = [e["equity"] for e in equity_curve]
    returns = np.diff(equities) / equities[:-1]
    total_return = (equities[-1] - equities[0]) / equities[0] * 100

    if len(returns) > 1 and np.std(returns) > 0:
        sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(252)
    else:
        sharpe = 0
    downside = returns[returns < 0]
    if len(downside) > 1 and np.std(downside) > 0:
        sortino = (np.mean(returns) / np.std(downside)) * np.sqrt(252)
    else:
        sortino = 0

    peak = equities[0]
    max_dd = 0
    for eq in equities:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100
        if dd > max_dd:
            max_dd = dd

    wins = [t for t in trades if t["pnl_pct"] > 0]
    losses = [t for t in trades if t["pnl_pct"] <= 0]
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    avg_win = np.mean([t["pnl_pct"] for t in wins]) if wins else 0
    avg_loss = abs(np.mean([t["pnl_pct"] for t in losses])) if losses else 0
    gross_win = sum(t["pnl_dollar"] for t in wins) if wins else 0
    gross_loss = abs(sum(t["pnl_dollar"] for t in losses)) if losses else 1
    profit_factor = gross_win / gross_loss if gross_loss > 0 else 0
    expectancy = (win_rate / 100 * avg_win) - ((100 - win_rate) / 100 * avg_loss)

    return {
        "total_return_pct": round(total_return, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate": round(win_rate, 1),
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy_pct": round(expectancy, 2),
    }


def _aggregate_positions(trades):
    position_map = {}
    for trade in trades:
        key = f"{trade.get('ticker', '?')}|{trade.get('entry_date', '')}"
        position = position_map.setdefault(key, {
            "position_id": key,
            "ticker": trade.get("ticker", "?"),
            "entry_date": trade.get("entry_date"),
            "exit_date": trade.get("exit_date"),
            "entry_price": float(trade.get("entry_price", 0) or 0),
            "initial_shares": float(trade.get("initial_shares", 0) or 0),
            "pnl_dollar": 0.0,
            "exit_value": 0.0,
            "closed_shares": 0.0,
            "tranches": 0,
            "reasons": [],
            "max_target_hit": 0,
            "final_reason": "",
        })
        shares = float(trade.get("shares", 0) or 0)
        exit_price = float(trade.get("exit_price", 0) or 0)
        reason = trade.get("reason", "")
        position["exit_date"] = max(str(position.get("exit_date") or ""), str(trade.get("exit_date") or ""))
        position["pnl_dollar"] += float(trade.get("pnl_dollar", 0) or 0)
        position["exit_value"] += exit_price * shares
        position["closed_shares"] += shares
        position["tranches"] += 1
        position["reasons"].append(reason)
        if reason == "APM_SCALE_T1":
            position["max_target_hit"] = max(position["max_target_hit"], 1)
        elif reason == "APM_SCALE_T2":
            position["max_target_hit"] = max(position["max_target_hit"], 2)
        elif reason == "APM_SCALE_T3":
            position["max_target_hit"] = max(position["max_target_hit"], 3)
        else:
            position["final_reason"] = reason

    positions = []
    for position in position_map.values():
        initial_cost = position["entry_price"] * position["initial_shares"]
        position["pnl_pct"] = (
            position["pnl_dollar"] / initial_cost * 100 if initial_cost > 0 else 0
        )
        position["pnl_dollar"] = round(position["pnl_dollar"], 2)
        position["pnl_pct"] = round(position["pnl_pct"], 2)
        position["closed_shares"] = round(position["closed_shares"], 6)
        positions.append(position)
    return positions


def _calc_position_metrics(position_trades):
    if not position_trades:
        return {
            "total_positions": 0, "wins": 0, "losses": 0,
            "win_rate": 0, "profit_factor": 0,
            "avg_win_pct": 0, "avg_loss_pct": 0,
            "expectancy_pct": 0,
        }
    wins = [p for p in position_trades if p["pnl_dollar"] > 0]
    losses = [p for p in position_trades if p["pnl_dollar"] <= 0]
    gross_profit = sum(p["pnl_dollar"] for p in wins)
    gross_loss = abs(sum(p["pnl_dollar"] for p in losses))
    avg_win = float(np.mean([p["pnl_pct"] for p in wins])) if wins else 0
    avg_loss = abs(float(np.mean([p["pnl_pct"] for p in losses]))) if losses else 0
    win_rate = len(wins) / len(position_trades) * 100
    expectancy = (win_rate / 100 * avg_win) - ((100 - win_rate) / 100 * avg_loss)
    return {
        "total_positions": len(position_trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else 999,
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "expectancy_pct": round(expectancy, 2),
    }


def _calc_apm_position_stats(position_trades):
    total = len(position_trades)
    t1 = sum(1 for p in position_trades if p["max_target_hit"] >= 1)
    t2 = sum(1 for p in position_trades if p["max_target_hit"] >= 2)
    t3 = sum(1 for p in position_trades if p["max_target_hit"] >= 3)
    stop_before_t1 = sum(1 for p in position_trades if p["final_reason"] == "STOP_LOSS")
    stop_after_t1 = sum(1 for p in position_trades if p["final_reason"] == "BREAK_EVEN_SL" and p["max_target_hit"] == 1)
    stop_after_t2 = sum(1 for p in position_trades if p["final_reason"] == "BREAK_EVEN_SL" and p["max_target_hit"] == 2)
    stop_after_t3 = sum(1 for p in position_trades if p["final_reason"] == "BREAK_EVEN_SL" and p["max_target_hit"] >= 3)
    end_runner = sum(1 for p in position_trades if p["final_reason"] == "END_OF_BACKTEST")
    return {
        "positions_total": total,
        "t1_reached": t1,
        "t2_reached": t2,
        "t3_reached": t3,
        "t1_reached_pct": round(t1 / total * 100, 1) if total else 0,
        "t2_reached_pct": round(t2 / total * 100, 1) if total else 0,
        "t3_reached_pct": round(t3 / total * 100, 1) if total else 0,
        "stopped_before_t1": stop_before_t1,
        "stopped_after_t1": stop_after_t1,
        "stopped_after_t2": stop_after_t2,
        "stopped_after_t3": stop_after_t3,
        "runners_closed_at_end": end_runner,
        "avg_exit_records_per_position": round(sum(p["tranches"] for p in position_trades) / total, 2) if total else 0,
    }


async def run_backtest(
    days: int = 180,
    min_confluence: float = 48,
    max_positions: int = 8,
    position_size_pct: float = 12.0,
    starting_capital: float = 100000,
    use_apm: bool = True,
    t1_ratio: float = 0.40,
    t2_ratio: float = 0.70,
    t3_ratio: float = 1.00,
    use_mtf: bool = True,
    use_momentum: bool = True,
    use_sector_bottom: bool = False,
    use_crash_deploy: bool = False,
    use_rotation: bool = False,
    use_sector_intelligence: bool = False,
    t1_size_pct: float = 30.0,
    t2_size_pct: float = 30.0,
    t3_size_pct: float = 25.0,
    floor_t1_pct: float = 0.0,
    floor_t2_pct: float = 3.0,
    floor_t3_pct: float = 8.0,
    min_holding_days: int = 1,
    use_dynamic_sizing: bool = False,
    use_apm_exit_proxy: bool = False,
    use_trend_leadership: bool = False,
    park_cash_in_spy: bool = False,
    trend_max_per_sector: int = 3,
    trend_max_from_high_pct: float = 10.0,
    trend_max_rsi: float = 80.0,
    trend_rs_lookback: int = 126,
    trend_slots: int = 4,
    core_spy_pct: float = 0.0,
    core_qqq_pct: float = 0.0,
    use_max_strategy: bool = True,
    use_alpha: bool = True,
    use_leadership: bool = False,
    use_bottom_entry: bool = False,
    lead_slots: int = 4,
    max_slots: int = 3,
    max_stop_cap_pct: float = 15.0,
    max_cycle_filter: bool = False,
    max_upper_position_pct: float = 60.0,
    max_upper_prior_advance_pct: float = 100.0,
    max_allow_rounding_exemption: bool = False,
    max_min_headroom_atr: float = 0.0,
    risk_pct_per_trade: float = 3.0,
    max_position_pct: float = 25.0,
    min_cash_reserve_pct: float = 5.0,
    risk_params: dict = None,
    on_progress=None,
):
    """
    Backtest allineato al live:
    - Alpha usa confluence multi-fattore (sottoinsieme calcolabile dai bar)
    - min_confluence default 48 (come live)
    - MTF / momentum sempre attivi
    - Flag sperimentali (sector_bottom, rotation, sector_intelligence, bottom_entry)
      forzati a False per non divergere dal live
    """
    # Forza comportamento live: niente toggle che creano scostamenti
    use_mtf = True
    use_momentum = True
    use_sector_bottom = False
    use_rotation = False
    use_sector_intelligence = False
    use_bottom_entry = False
    db = get_db()
    from app.services.data_fetcher import SECTOR_STOCKS
    universe_sector = {}
    async for asset_doc in db.assets.find({}, {"ticker": 1, "sector_code": 1}):
        asset_ticker = asset_doc.get("ticker")
        if asset_ticker:
            universe_sector[asset_ticker] = asset_doc.get("sector_code")
    for sec, tickers in SECTOR_STOCKS.items():
        for tk in tickers:
            if not universe_sector.get(tk):
                universe_sector[tk] = sec
    reference_tickers = {"SPY", "QQQ", "IWM", "RSP"} | set(SECTOR_BOTTOM_CFG.keys())
    tradable_tickers = {tk for tk in universe_sector if tk not in reference_tickers}
    wanted = sorted(tradable_tickers | reference_tickers)
    # Finestra del test più lo storico indicatori. A fette, e solo i campi usati:
    # un colpo solo con 495 titoli supera i 512 MB di Render.
    need = days + 260
    ticker_bars = {}
    all_dates = set()
    for start in range(0, len(wanted), 40):
        chunk = wanted[start:start + 40]
        docs = await db.stock_bars.find(
            {"ticker": {"$in": chunk}},
            {"ticker": 1, "bars": {"$slice": -need}},
        ).to_list(len(chunk) + 2)
        for doc in docs:
            ticker = doc.get("ticker")
            raw = doc.get("bars") or []
            if len(raw) < 60 or not ticker:
                continue
            bars = [{"date": b.get("date"), "o": b.get("o"), "h": b.get("h"), "l": b.get("l"), "c": b.get("c"), "v": b.get("v")} for b in raw]
            ticker_bars[ticker] = bars
            if ticker in tradable_tickers or ticker == "SPY":
                for b in bars:
                    all_dates.add(b["date"])
        del docs
    if not ticker_bars:
        return {"error": "No stock_bars data available"}

    sorted_dates = sorted(all_dates)
    backtest_dates = sorted_dates[-days:] if len(sorted_dates) > days else sorted_dates
    coverage_counts = sorted(len(bars) for tk, bars in ticker_bars.items() if tk in tradable_tickers)
    executed_days = len(backtest_dates)
    complete = sum(1 for count in coverage_counts if count >= executed_days)
    data_coverage = {
        "requested_days": days,
        "executed_days": executed_days,
        "available_market_days": len(sorted_dates),
        "tickers_total": len(coverage_counts),
        "tickers_complete": complete,
        "coverage_pct": round(complete / len(coverage_counts) * 100, 1) if coverage_counts else 0,
        "bars_min": min(coverage_counts) if coverage_counts else 0,
        "bars_median": int(np.median(coverage_counts)) if coverage_counts else 0,
        "bars_max": max(coverage_counts) if coverage_counts else 0,
        "is_full_period": executed_days >= days,
        "universe_assets": len(tradable_tickers),
        "universe_with_bars": sum(1 for tk in ticker_bars if tk in tradable_tickers),
        "universe_missing_bars": sorted(tk for tk in tradable_tickers if tk not in ticker_bars)[:40],
    }

    # 🆕 Mappe per Sector Bottom Detector
    ticker_to_sector = {tk: sec for tk, sec in universe_sector.items() if tk in ticker_bars and sec}
    # date -> index per ogni ticker (per 200SMA veloce)
    date_idx_map = {}
    for tk, bars in ticker_bars.items():
        date_idx_map[tk] = {b["date"]: i for i, b in enumerate(bars)}
    ticker_series = {tk: _build_series(bars) for tk, bars in ticker_bars.items()}
    sector_bottom_cache = {}   # date -> {sector: weight}
    sector_bottom_hits = {}    # sector -> count (debug)
    # 🆕 Mappa settore -> ETF (per rotazione: gli ETF devono essere in ticker_bars)
    sector_etf_map = {s: s for s in SECTOR_BOTTOM_CFG if s in ticker_bars}
    rotation_cache = {}
    rotation_hits = {}
    sector_intelligence_cache = {}
    sector_intelligence_entries = {}
    sector_intelligence_promoted = 0
    sector_intelligence_penalized_out = 0
    backtest_date_index = {date: i for i, date in enumerate(backtest_dates)}
    max_signals_by_date = {}
    max_signals_loaded = 0
    max_filter_stats = {"cycle_blocked": 0, "exemption_removed": 0, "headroom_blocked": 0, "exemption_kept": 0}
    if use_max_strategy and backtest_dates:
        from app.services.max_backtest_scan import SCAN_VERSION as MAX_SCAN_VERSION
        async for signal in db.max_backtest_signals.find(
            {"qualified": True, "version": MAX_SCAN_VERSION, "date": {"$gte": sorted_dates[max(0, len(sorted_dates) - days - 30)], "$lte": backtest_dates[-1]}},
            {"_id": 0, "ticker": 1, "date": 1, "status": 1, "order_action": 1, "trade_ready": 1,
             "trigger_price": 1, "maximum_entry_price": 1, "invalidation_price": 1, "atr14": 1,
             "rebound_quality": 1, "rebound_score": 1, "hell_days": 1, "drawdown_pct": 1, "strategy_eligible": 1,
             "trigger_source": 1, "strategy_type": 1, "max_score": 1,
             "cycle_usable": 1, "cycle_position_pct": 1, "cycle_prior_advance_pct": 1,
             "rounding_exemption_used": 1, "overhead_headroom_atr": 1},
        ):
            if signal.get("ticker") not in tradable_tickers or signal.get("ticker") not in ticker_bars:
                continue
            if signal.get("rounding_exemption_used"):
                if not max_allow_rounding_exemption:
                    max_filter_stats["exemption_removed"] += 1
                    continue
                max_filter_stats["exemption_kept"] += 1
            if (
                max_cycle_filter
                and signal.get("cycle_usable")
                and (signal.get("cycle_position_pct") or 0) > max_upper_position_pct
                and (signal.get("cycle_prior_advance_pct") or 0) >= max_upper_prior_advance_pct
            ):
                max_filter_stats["cycle_blocked"] += 1
                continue
            headroom = signal.get("overhead_headroom_atr")
            if max_min_headroom_atr > 0 and headroom is not None and headroom < max_min_headroom_atr:
                max_filter_stats["headroom_blocked"] += 1
                continue
            # Filtro rebound: se presente, scarta NONE/WEAK per avvicinarsi al live
            rq = signal.get("rebound_quality")
            if rq in ("NONE", "WEAK") and signal.get("max_score", 0) < 70:
                max_filter_stats["rebound_weak_skipped"] = max_filter_stats.get("rebound_weak_skipped", 0) + 1
                continue
            max_signals_by_date.setdefault(signal["date"], []).append(signal)
            max_signals_loaded += 1
    max_setups = {}
    max_structure = {}
    max_stats = {
        "enabled": use_max_strategy,
        "signals_loaded": max_signals_loaded,
        "setups_activated": 0,
        "entries": 0,
        "entries_by_status": {},
        "expired": 0,
        "invalidated_before_entry": 0,
        "skipped_above_max_entry": 0,
        "stop_capped": 0,
        "no_slot": 0,
        "filters": max_filter_stats,
    }

    # 🆕 Crash Deploy: SPY closes indicizzate per data
    spy_doc_cd = await db.stock_bars.find_one({"ticker": "SPY"})
    spy_bars_cd = spy_doc_cd.get("bars", []) if spy_doc_cd else []
    spy_close_by_date = {}
    spy_closes_ordered = []
    for b in sorted(spy_bars_cd, key=lambda x: x["date"]):
        if b.get("c"):
            spy_closes_ordered.append(b["c"])
            spy_close_by_date[b["date"]] = len(spy_closes_ordered)  # n. closes fino a qui
    spy_position = None   # posizione SPY del crash deploy
    crash_deploy_events = []
    crash_reserve = 0.0   # capitale accantonato (munizione)

    cash = starting_capital
    positions = {}
    trades = []
    equity_curve = []
    scale_out_events = 0
    mtf_debug = {}
    risk_params = risk_params or {}
    closed_position_returns = []
    realized_by_position = {}
    sizing_samples = []
    regime_samples = []
    dps_samples = []
    kelly_samples = []
    sizing_blocked_cash = 0
    sizing_blocked_risk = 0
    apm_exit_proxy_events = 0
    trend_params = {
        "max_from_high_pct": trend_max_from_high_pct,
        "max_rsi": trend_max_rsi,
        "max_day_change_pct": 8.0,
        "max_atr_above_ema20": 2.0,
        "rs_lookback": max(63, min(int(trend_rs_lookback), 200)),
        "min_rs_excess_pct": 0.0,
    }
    position_channels = {}
    trend_signal_days = 0
    trend_candidates_total = 0
    trend_entries = 0
    trend_sector_blocked = 0
    trend_exit_events = 0
    park_shares = 0.0
    park_days = 0
    park_value_samples = []
    park_buys = 0
    last_spy_close = None
    core_spy_pct = max(0.0, min(float(core_spy_pct or 0), 90.0))
    core_shares = 0.0
    qqq_shares = 0.0
    qqq_invested = 0.0
    core_invested = 0.0
    crash_cash_in = 0.0
    crash_cash_out = 0.0
    crash_freed_swing = 0.0

    for day_number, date in enumerate(backtest_dates):
        if day_number % 3 == 0:
            await asyncio.sleep(0)
        if on_progress and day_number % 5 == 0:
            on_progress(day_number, len(backtest_dates))
        if core_spy_pct > 0 and core_shares == 0 and date in spy_close_by_date:
            core_price = spy_closes_ordered[spy_close_by_date[date] - 1]
            core_invested = cash * core_spy_pct / 100
            core_shares = core_invested / core_price
            cash -= core_invested
        if core_qqq_pct > 0 and qqq_shares == 0:
            qqq_bar = _bar_on(ticker_series, ticker_bars, "QQQ", date)
            if qqq_bar and qqq_bar.get("c"):
                qqq_invested = cash * core_qqq_pct / 100
                qqq_shares = qqq_invested / qqq_bar["c"]
                cash -= qqq_invested
        # ===== 0. CRASH DEPLOY a FETTE progressive (Progetto Alpha) =====
        # Entry scalato: più il mercato crolla, più carichi. Libera capitale dallo
        # swing per avere munizioni. Tiene fino al massimo precedente, poi lascia
        # una fetta minima a correre (long-term).
        crash_level = "NORMAL"
        if use_crash_deploy and date in spy_close_by_date:
            n_closes = spy_close_by_date[date]
            spy_closes_upto = spy_closes_ordered[:n_closes]
            spy_dd = _spy_drawdown_at(spy_closes_upto)
            spy_peak = max(spy_closes_upto) if spy_closes_upto else 0
            spy_price_today = spy_closes_ordered[n_closes - 1]

            fette = [
                {"dd": -8,  "id": 1, "frac": 0.30},
                {"dd": -15, "id": 2, "frac": 0.40},
                {"dd": -25, "id": 3, "frac": 0.30},
            ]
            if spy_position is None:
                spy_position = {"shares": 0.0, "invested": 0.0, "fette_done": set(),
                                "entry_dates": [], "peak_at_entry": spy_peak,
                                "trimmed": False}

            # 🆕 LIBERA CAPITALE: solo a drawdown BEAR (-15%+), non nei dip da bull.
            # Nei bull un -8% è un pullback normale → NON liberare swing (perderesti il rally).
            for f in fette:
                if spy_dd <= f["dd"] and f["id"] not in spy_position["fette_done"]:
                    if f["id"] == 2 and positions:  # libera solo dalla fetta 2 (-15% = bear vero)
                        # libera ~50% dello swing (chiudi metà posizioni al prezzo corrente)
                        for tk in list(positions.keys()):
                            p = positions[tk]
                            bp = _bar_on(ticker_series, ticker_bars, tk, date)
                            px = bp["c"] if bp else p.get("last_price", p["entry_price"])
                            freed = px * p["shares"] * 0.5
                            cash += freed
                            crash_freed_swing += freed
                            p["shares"] *= 0.5
                        crash_deploy_events.append(
                            {"date": date, "action": "FREE_CAPITAL",
                             "spy_dd": round(spy_dd, 1), "note": "liberato 50% swing"})

                    deploy_cash = cash * f["frac"]
                    if deploy_cash > 100:
                        sh = deploy_cash / spy_price_today
                        spy_position["shares"] += sh
                        spy_position["invested"] += deploy_cash
                        spy_position["fette_done"].add(f["id"])
                        spy_position["peak_at_entry"] = max(spy_position["peak_at_entry"], spy_peak)
                        cash -= deploy_cash
                        crash_cash_in += deploy_cash
                        crash_deploy_events.append(
                            {"date": date, "action": f"DEPLOY_FETTA_{f['id']}",
                             "spy_dd": round(spy_dd, 1), "spy_price": round(spy_price_today, 2),
                             "cash_used": round(deploy_cash, 2)})

            # 🆕 USCITA: quando SPY torna al massimo precedente → vendi 80%,
            # lascia il 20% a correre (fetta minima long-term).
            if (spy_position and spy_position["shares"] > 0
                    and not spy_position["trimmed"]
                    and spy_price_today >= spy_position["peak_at_entry"]):
                sell_sh = spy_position["shares"] * 0.80
                exit_val = sell_sh * spy_price_today
                cash += exit_val
                crash_cash_out += exit_val
                invested = spy_position["invested"]
                sold_cost = invested * 0.80
                pnl_spy = (exit_val - sold_cost) / sold_cost * 100 if sold_cost > 0 else 0
                spy_position["shares"] -= sell_sh
                spy_position["invested"] -= sold_cost
                spy_position["trimmed"] = True
                crash_deploy_events.append(
                    {"date": date, "action": "TRIM_80_AT_PEAK", "pnl_pct": round(pnl_spy, 2),
                     "value": round(exit_val, 2), "spy_price": round(spy_price_today, 2)})

        # ===== 1. GESTIONE POSIZIONI APERTE (APM logic) =====
        for ticker in list(positions.keys()):
            pos = positions[ticker]
            bars = ticker_bars.get(ticker, [])
            bar = _bar_on(ticker_series, ticker_bars, ticker, date)
            if not bar:
                continue

            high = bar["h"]
            low = bar["l"]
            close = bar["c"]
            entry = pos["entry_price"]
            pos["last_price"] = close

            if use_apm and pos.get("channel") != "LEAD":
                # APM Adaptive scale-out multi-target
                pnl_pct_high = (high - entry) / entry * 100
                entry_idx = pos.get("entry_index", backtest_date_index.get(pos["entry_date"], 0))
                holding_days = backtest_date_index.get(date, entry_idx) - entry_idx
                can_scale = holding_days >= min_holding_days

                if can_scale and pos["last_target_hit"] < 1 and pos.get("t1_pct") and pnl_pct_high >= pos["t1_pct"]:
                    exit_price = entry * (1 + pos["t1_pct"] / 100)
                    qty_close = min(pos["shares"], pos["initial_shares"] * (t1_size_pct / 100))
                    pnl_d = (exit_price - entry) * qty_close
                    cash += exit_price * qty_close
                    realized_by_position[(ticker, pos["entry_date"])] = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                    pos["shares"] -= qty_close
                    pos["last_target_hit"] = 1
                    pos["sl"] = max(pos["sl"], entry * (1 + floor_t1_pct / 100))
                    scale_out_events += 1
                    trades.append({
                        "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                        "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                        "shares": qty_close, "initial_shares": pos["initial_shares"],
                        "pnl_pct": round(pos["t1_pct"], 2), "pnl_dollar": round(pnl_d, 2),
                        "reason": "APM_SCALE_T1",
                    })
                elif can_scale and pos["last_target_hit"] == 1 and pos.get("t2_pct") and pnl_pct_high >= pos["t2_pct"]:
                    exit_price = entry * (1 + pos["t2_pct"] / 100)
                    qty_close = min(pos["shares"], pos["initial_shares"] * (t2_size_pct / 100))
                    pnl_d = (exit_price - entry) * qty_close
                    cash += exit_price * qty_close
                    realized_by_position[(ticker, pos["entry_date"])] = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                    pos["shares"] -= qty_close
                    pos["last_target_hit"] = 2
                    pos["sl"] = max(pos["sl"], entry * (1 + floor_t2_pct / 100))
                    scale_out_events += 1
                    trades.append({
                        "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                        "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                        "shares": qty_close, "initial_shares": pos["initial_shares"],
                        "pnl_pct": round(pos["t2_pct"], 2), "pnl_dollar": round(pnl_d, 2),
                        "reason": "APM_SCALE_T2",
                    })
                elif can_scale and pos["last_target_hit"] == 2 and pos.get("t3_pct") and pnl_pct_high >= pos["t3_pct"]:
                    exit_price = entry * (1 + pos["t3_pct"] / 100)
                    qty_close = min(pos["shares"], pos["initial_shares"] * (t3_size_pct / 100))
                    pnl_d = (exit_price - entry) * qty_close
                    cash += exit_price * qty_close
                    realized_by_position[(ticker, pos["entry_date"])] = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                    pos["shares"] -= qty_close
                    pos["last_target_hit"] = 3
                    pos["sl"] = max(pos["sl"], entry * (1 + floor_t3_pct / 100))
                    scale_out_events += 1
                    trades.append({
                        "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                        "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                        "shares": qty_close, "initial_shares": pos["initial_shares"],
                        "pnl_pct": round(pos["t3_pct"], 2), "pnl_dollar": round(pnl_d, 2),
                        "reason": "APM_SCALE_T3",
                    })
                elif can_scale and pos["last_target_hit"] == 3 and pos.get("moon_pct") and pnl_pct_high >= pos["moon_pct"] and pos["shares"] > 0:
                    exit_price = entry * (1 + pos["moon_pct"] / 100)
                    qty_close = pos["shares"]
                    pnl_d = (exit_price - entry) * qty_close
                    cash += exit_price * qty_close
                    realized_by_position[(ticker, pos["entry_date"])] = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                    pos["shares"] = 0
                    pos["last_target_hit"] = 4
                    scale_out_events += 1
                    trades.append({
                        "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                        "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                        "shares": qty_close, "initial_shares": pos["initial_shares"],
                        "pnl_pct": round(pos["moon_pct"], 2), "pnl_dollar": round(pnl_d, 2),
                        "reason": "APM_SCALE_MOON",
                    })
                    del positions[ticker]
                    continue
                if use_apm_exit_proxy and holding_days >= min_holding_days:
                    idx_now = date_idx_map.get(ticker, {}).get(date)
                    bars_now = bars[:idx_now + 1] if idx_now is not None else []
                    should_exit, negative_factors = _apm_exit_proxy(bars_now, entry)
                    if should_exit:
                        exit_price = close
                        pnl_pct = (exit_price - entry) / entry * 100
                        pnl_d = (exit_price - entry) * pos["shares"]
                        cash += exit_price * pos["shares"]
                        total_realized = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                        initial_cost = entry * pos["initial_shares"]
                        closed_position_returns.append(total_realized / initial_cost * 100 if initial_cost > 0 else 0)
                        trades.append({
                            "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                            "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                            "shares": pos["shares"], "initial_shares": pos["initial_shares"],
                            "pnl_pct": round(pnl_pct, 2), "pnl_dollar": round(pnl_d, 2),
                            "reason": "APM_EXIT_PROXY", "negative_factors": negative_factors,
                        })
                        apm_exit_proxy_events += 1
                        del positions[ticker]
                        continue


                if pos.get("channel") == "LEAD" and holding_days >= min_holding_days:
                    idx_now = date_idx_map.get(ticker, {}).get(date)
                    regime_off = not _lead_on(ticker_bars, date_idx_map, date)
                    lost_trend = idx_now is not None and close < ticker_series[ticker]["ema50"][idx_now]
                    if regime_off or lost_trend:
                        exit_price = close
                        pnl_d = (exit_price - entry) * pos["shares"]
                        cash += exit_price * pos["shares"]
                        trades.append({
                            "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                            "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                            "shares": pos["shares"], "initial_shares": pos["initial_shares"],
                            "pnl_pct": round((exit_price / entry - 1) * 100, 2), "pnl_dollar": round(pnl_d, 2),
                            "reason": "LEAD_OFF" if regime_off else "LEAD_LOST_TREND",
                        })
                        del positions[ticker]
                        continue

                if pos.get("channel") == "TREND" and holding_days >= min_holding_days:
                    idx_now = date_idx_map.get(ticker, {}).get(date)
                    if idx_now is not None and _trend_exit_signal(bars[:idx_now + 1]):
                        exit_price = close
                        pnl_pct = (exit_price - entry) / entry * 100
                        pnl_d = (exit_price - entry) * pos["shares"]
                        cash += exit_price * pos["shares"]
                        total_realized = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                        initial_cost = entry * pos["initial_shares"]
                        closed_position_returns.append(total_realized / initial_cost * 100 if initial_cost > 0 else 0)
                        trades.append({
                            "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                            "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                            "shares": pos["shares"], "initial_shares": pos["initial_shares"],
                            "pnl_pct": round(pnl_pct, 2), "pnl_dollar": round(pnl_d, 2),
                            "reason": "TREND_EXIT_EMA50",
                        })
                        trend_exit_events += 1
                        del positions[ticker]
                        continue

                # SL hit (su qualsiasi residuo)
                if low <= pos["sl"]:
                    exit_price = pos["sl"]
                    pnl_pct = (exit_price - entry) / entry * 100
                    pnl_d = (exit_price - entry) * pos["shares"]
                    cash += exit_price * pos["shares"]
                    total_realized = realized_by_position.get((ticker, pos["entry_date"]), 0) + pnl_d
                    initial_cost = entry * pos["initial_shares"]
                    closed_position_returns.append(total_realized / initial_cost * 100 if initial_cost > 0 else 0)
                    reason = "BREAK_EVEN_SL" if pos["last_target_hit"] >= 1 else "STOP_LOSS"
                    trades.append({
                        "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                        "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                        "shares": pos["shares"], "initial_shares": pos["initial_shares"],
                        "pnl_pct": round(pnl_pct, 2), "pnl_dollar": round(pnl_d, 2),
                        "reason": reason,
                    })
                    del positions[ticker]
                    continue

            else:
                # Modalità semplice (no APM): SL/TP fissi
                if low <= pos["sl"]:
                    exit_price = pos["sl"]
                    reason = "STOP_LOSS"
                elif high >= pos["tp"]:
                    exit_price = pos["tp"]
                    reason = "TAKE_PROFIT"
                else:
                    continue
                pnl_pct = (exit_price - entry) / entry * 100
                pnl_d = (exit_price - entry) * pos["shares"]
                cash += exit_price * pos["shares"]
                trades.append({
                    "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": date,
                    "entry_price": round(entry, 2), "exit_price": round(exit_price, 2),
                    "pnl_pct": round(pnl_pct, 2), "pnl_dollar": round(pnl_d, 2),
                    "reason": reason,
                })
                del positions[ticker]

        # ===== 2. ENTRIES =====
        # 🆕 Settori in bottom a questa data (cache per performance)
        bottom_sectors = {}
        if use_sector_bottom:
            if date not in sector_bottom_cache:
                sector_bottom_cache[date] = _sectors_in_bottom_at(
                    ticker_bars, ticker_to_sector, date_idx_map, date
                )
            bottom_sectors = sector_bottom_cache[date]
            for sec in bottom_sectors:
                sector_bottom_hits[sec] = sector_bottom_hits.get(sec, 0) + 1

        # 🆕 Rotazione settoriale a questa data
        rotation_signals = {}
        if use_rotation:
            if date not in rotation_cache:
                rotation_cache[date] = _sector_rotation_at(
                    ticker_bars, sector_etf_map, date_idx_map, date)
            rotation_signals = rotation_cache[date]
            for sec, sig in rotation_signals.items():
                if sig in ("EXPLOSIVE", "ROTATING_IN"):
                    rotation_hits[sec] = rotation_hits.get(sec, 0) + 1

        sector_intelligence = {}
        if use_sector_intelligence:
            if date not in sector_intelligence_cache:
                sector_intelligence_cache[date] = _sector_intelligence_at(ticker_bars, sector_etf_map, date_idx_map, date, 63)
            sector_intelligence = sector_intelligence_cache[date]
        n_spy_today = spy_close_by_date.get(date, 0)
        spy_upto_today = spy_closes_ordered[:n_spy_today] if n_spy_today else []
        _, regime_today = _historical_regime_multiplier(spy_upto_today)
        if spy_upto_today:
            last_spy_close = spy_upto_today[-1]
        if park_shares > 0 and last_spy_close:
            cash += park_shares * last_spy_close
            park_shares = 0.0
        trend_active_today = use_trend_leadership and regime_today in ("BULL", "NEUTRAL") and len(spy_upto_today) >= 130
        if trend_active_today:
            trend_signal_days += 1

        max_candidates = []
        if use_max_strategy:
            for signal in max_signals_by_date.get(date, []):
                if signal["ticker"] not in positions:
                    max_setups[signal["ticker"]] = {**signal, "start_index": backtest_date_index.get(date, 0)}
                    max_stats["setups_activated"] += 1
            today_index = backtest_date_index.get(date, 0)
            bottom_today = _sectors_capitulating(ticker_bars, ticker_to_sector, date_idx_map, date) if use_bottom_entry else set()
            if use_bottom_entry and bottom_today:
                max_stats["bottom_days"] = max_stats.get("bottom_days", 0) + 1
            for max_ticker in list(max_setups.keys()):
                setup_info = max_setups[max_ticker]
                if max_ticker in positions:
                    del max_setups[max_ticker]
                    continue
                bar = _bar_on(ticker_series, ticker_bars, max_ticker, date)
                if not bar:
                    continue
                age = today_index - setup_info["start_index"]
                if age > 15:
                    max_stats["expired"] += 1
                    del max_setups[max_ticker]
                    continue
                if age == 0:
                    continue
                trigger = setup_info.get("trigger_price") or 0
                maximum_entry = setup_info.get("maximum_entry_price") or 0
                invalidation = setup_info.get("invalidation_price") or 0
                if invalidation and bar["c"] <= invalidation:
                    max_stats["invalidated_before_entry"] += 1
                    del max_setups[max_ticker]
                    continue
                status = setup_info.get("status")
                score = float(setup_info.get("max_score") or 0)
                # Entry window allargato come nel live (buffer 1.5%, 3% se score alto)
                buffer = 0.03 if score >= 75 else 0.015
                max_entry_allowed = maximum_entry * (1 + buffer) if maximum_entry else 0
                entry_px = None
                conditional = False
                if status in ("CONFIRMED_4H", "CONFIRMED_DAILY"):
                    if age == 1:
                        entry_px = bar.get("o") or bar["c"]
                elif status == "WAIT_RETEST":
                    if bar["l"] <= max_entry_allowed and bar["c"] >= trigger:
                        entry_px = bar["c"]
                elif status == "ARMED":
                    # ARMED = ordine condizionale: entra solo se il prezzo tocca il trigger
                    if bar["h"] >= trigger and bar["c"] <= max_entry_allowed:
                        entry_px = max(bar.get("o") or trigger, trigger)
                        conditional = True
                elif bar["h"] >= trigger:
                    entry_px = max(bar.get("o") or trigger, trigger)
                if entry_px is None:
                    continue
                if max_entry_allowed and entry_px > max_entry_allowed:
                    max_stats["skipped_above_max_entry"] += 1
                    if status in ("CONFIRMED_4H", "CONFIRMED_DAILY") or bar["c"] > max_entry_allowed:
                        del max_setups[max_ticker]
                    continue
                stop_floor = entry_px * (1 - max_stop_cap_pct / 100)
                stop_px = max(invalidation, stop_floor) if invalidation else stop_floor
                if invalidation and invalidation < stop_floor:
                    max_stats["stop_capped"] += 1
                if stop_px >= entry_px:
                    del max_setups[max_ticker]
                    continue
                structure = None
                idx_now = date_idx_map.get(max_ticker, {}).get(date)
                if idx_now:
                    structure = _max_structure_targets(ticker_bars.get(max_ticker, [])[:idx_now], entry_px)
                if structure:
                    max_structure[max_ticker] = structure
                    far = structure.get("moon_pct") or structure.get("t3_pct") or structure["t1_pct"]
                    target_price = entry_px * (1 + far / 100)
                else:
                    atr_value = setup_info.get("atr14") or entry_px * 0.02
                    target_pct = min(40.0, max(8.0, atr_value / entry_px * 100 * 4.0))
                    target_price = entry_px * (1 + target_pct / 100)
                if use_bottom_entry and ticker_to_sector.get(max_ticker) not in bottom_today:
                    max_stats["bottom_blocked"] = max_stats.get("bottom_blocked", 0) + 1
                    continue
                max_candidates.append((
                    max_ticker, float(setup_info.get("max_score") or 0), entry_px, target_price,
                    stop_px, f"max_{(status or '').lower()}", 0, 0, 0.0, {}, "MAX",
                ))

        if len(positions) < max_positions:
            candidates = []
            trend_candidates = []
            for ticker, bars in ticker_bars.items():
                if ticker in positions or ticker not in tradable_tickers:
                    continue
                idx = date_idx_map.get(ticker, {}).get(date)
                if idx is None or idx < 50:
                    continue
                series = ticker_series[ticker]
                _wt, _ws = _fast_weekly_trend(series, idx)
                mtf_debug[_wt] = mtf_debug.get(_wt, 0) + 1
                if trend_active_today:
                    trend_signal = _fast_trend_leadership_signal(series, idx, spy_upto_today, _wt, trend_params)
                    if trend_signal:
                        trend_candidates.append((ticker, trend_signal))
                if not use_alpha:
                    continue
                conf, target_price, stop_price, setup = _fast_confluence_and_target(series, idx, use_mtf=use_mtf, use_momentum=use_momentum)
                entry_close = series["c"][idx]

                # 🆕 SECTOR BOTTOM BOOST
                sec = ticker_to_sector.get(ticker)
                sec_weight = bottom_sectors.get(sec, 0)
                if sec_weight > 0:
                    conf += min(25, sec_weight)

                # 🆕 SECTOR ROTATION FILTER (metodo Rea): SCARTA i titoli dei settori
                # da cui i soldi escono (ROTATING_OUT). Compra solo dove il capitale
                # resta o rientra. Boost extra sugli EXPLOSIVE.
                if use_rotation:
                    rsig = rotation_signals.get(sec, "NEUTRAL")
                    if rsig == "ROTATING_OUT":
                        continue   # 🚫 filtro netto: salta il titolo
                    elif rsig == "EXPLOSIVE":
                        conf += 8   # premia i settori esplosivi
                    elif rsig == "ROTATING_IN":
                        conf += 4

                confluence_before_sector = conf
                sector_signal = sector_intelligence.get(sec, {})
                sector_adjustment = float(sector_signal.get("adjustment", 0) or 0) if use_sector_intelligence else 0.0
                conf = max(0, min(100, conf + sector_adjustment))
                if use_sector_intelligence and confluence_before_sector < min_confluence <= conf:
                    sector_intelligence_promoted += 1
                if use_sector_intelligence and confluence_before_sector >= min_confluence > conf:
                    sector_intelligence_penalized_out += 1
                if conf >= min_confluence:
                    entry_price = entry_close
                    candidates.append((ticker, conf, entry_price, target_price, stop_price, setup, sec_weight, confluence_before_sector, sector_adjustment, sector_signal))
            candidates.sort(key=lambda x: x[1], reverse=True)
            slots = max_positions - len(positions)
            open_trend = sum(1 for p in positions.values() if p.get("channel") == "TREND")
            open_max = sum(1 for p in positions.values() if p.get("channel") == "MAX")
            open_alpha = len(positions) - open_trend - open_max
            reserved_max = max(0, min(int(max_slots), max_positions)) if use_max_strategy else 0
            max_free = max(0, min(slots, reserved_max - open_max))
            # Rank: rebound STRONG/GOOD first, then score
            quality_rank = {"STRONG": 0, "GOOD": 1, "WEAK": 2, "NONE": 3}
            max_candidates.sort(key=lambda c: -c[1])
            selected = []
            for max_candidate in max_candidates:
                if len(selected) >= max_free:
                    max_stats["no_slot"] += 1
                    continue
                selected.append(max_candidate)
                del max_setups[max_candidate[0]]
            slots_after_max = slots - len(selected)
            reserved_trend = max(0, min(int(trend_slots), max_positions)) if use_trend_leadership else 0
            alpha_slots = max(0, min(slots_after_max, max_positions - reserved_trend - reserved_max - open_alpha))
            trend_free = max(0, min(slots_after_max - alpha_slots, reserved_trend - open_trend))
            max_chosen = {item[0] for item in selected}
            selected.extend(candidate + ("ALPHA",) for candidate in candidates if candidate[0] not in max_chosen)
            selected = selected[:len(max_chosen) + alpha_slots]
            trend_limit = len(selected) + trend_free
            if trend_candidates:
                trend_candidates_total += len(trend_candidates)
                trend_candidates.sort(key=lambda item: item[1]["score"], reverse=True)
                chosen = {item[0] for item in selected}
                sector_load = {}
                for open_ticker in positions:
                    open_sector = ticker_to_sector.get(open_ticker)
                    sector_load[open_sector] = sector_load.get(open_sector, 0) + 1
                for item in selected:
                    item_sector = ticker_to_sector.get(item[0])
                    sector_load[item_sector] = sector_load.get(item_sector, 0) + 1
                for trend_ticker, signal in trend_candidates:
                    if len(selected) >= trend_limit:
                        break
                    if trend_ticker in chosen:
                        continue
                    trend_sector = ticker_to_sector.get(trend_ticker)
                    if sector_load.get(trend_sector, 0) >= trend_max_per_sector:
                        trend_sector_blocked += 1
                        continue
                    sector_load[trend_sector] = sector_load.get(trend_sector, 0) + 1
                    chosen.add(trend_ticker)
                    selected.append((
                        trend_ticker, signal["score"], signal["entry_price"], signal["target_price"],
                        signal["stop_price"], "trend_leadership", 0, signal["score"], 0.0, {}, "TREND",
                    ))

            if use_leadership and _lead_on(ticker_bars, date_idx_map, date):
                open_lead = sum(1 for p in positions.values() if p.get("channel") == "LEAD")
                free = max(0, lead_slots - open_lead)
                qqq_series = ticker_series.get("QQQ")
                qqq_idx = date_idx_map.get("QQQ", {}).get(date)
                leads = []
                held = set(positions) | {item[0] for item in selected}
                for ticker, series in ticker_series.items():
                    if ticker in held or ticker not in tradable_tickers:
                        continue
                    idx = date_idx_map.get(ticker, {}).get(date)
                    if idx is None:
                        continue
                    signal = _lead_signal(series, idx, qqq_series, qqq_idx) if qqq_series else None
                    if signal:
                        leads.append((ticker, signal))
                leads.sort(key=lambda item: item[1]["score"], reverse=True)
                for ticker, signal in leads[:free]:
                    selected.append((
                        ticker, signal["score"], signal["entry"], signal["entry"] * 1.4,
                        signal["stop"], "leadership", 0, signal["score"], 0.0, {}, "LEAD",
                    ))

            for ticker, conf, entry_price, target_price, stop_price, setup, sec_weight, confluence_before_sector, sector_adjustment, sector_signal, channel in selected:
                size_mult = 1.0 + min(0.5, sec_weight / 46) if sec_weight > 0 else 1.0
                regime_multiplier = 1.0
                regime_name = "FIXED"
                dps_multiplier = 1.0
                kelly_multiplier = 1.0
                equity_now = equity_curve[-1]["equity"] if equity_curve else starting_capital
                stop_distance_pct = abs(entry_price - stop_price) / entry_price * 100 if entry_price > 0 else 0
                target_distance_pct = (target_price - entry_price) / entry_price * 100 if entry_price > 0 else 0
                risk_reward = target_distance_pct / stop_distance_pct if stop_distance_pct > 0 else 0

                if use_dynamic_sizing:
                    n_spy = spy_close_by_date.get(date, 0)
                    spy_upto = spy_closes_ordered[:n_spy] if n_spy else []
                    regime_multiplier, regime_name = _historical_regime_multiplier(spy_upto)
                    tape_bias = _cash_tape_bias(ticker_bars, date_idx_map, date)
                    regime_multiplier = max(0.0, min(1.2, regime_multiplier + tape_bias * 0.10))
                    dps_multiplier = _dps_multiplier_bt(risk_reward, conf, risk_params)
                    hmm_multiplier = _hmm_multiplier_bt(ticker_bars, date_idx_map, date)
                    dynamic_pct = position_size_pct * regime_multiplier * dps_multiplier * hmm_multiplier
                    pct_cap = equity_now * min(dynamic_pct / 100, max_position_pct / 100)
                    risk_cap = equity_now * (risk_pct_per_trade / 100) * regime_multiplier
                    by_risk = risk_cap / (stop_distance_pct / 100) if stop_distance_pct > 0 else 0
                    cash_reserve = equity_now * (min_cash_reserve_pct / 100)
                    available_cash = max(0, cash - cash_reserve)
                    notional = min(pct_cap, by_risk, available_cash)
                    if by_risk <= 0 or pct_cap <= 0:
                        sizing_blocked_risk += 1
                    if available_cash < 100:
                        sizing_blocked_cash += 1
                    sizing_samples.append(notional / equity_now * 100 if equity_now > 0 else 0)
                    regime_samples.append(regime_multiplier)
                    dps_samples.append(dps_multiplier)
                    kelly_samples.append(kelly_multiplier)
                else:
                    notional = cash * (position_size_pct / 100) * size_mult
                    if notional < 100 or notional > cash:
                        notional = min(cash * (position_size_pct / 100), cash)

                if notional < 100 or notional > cash:
                    continue
                shares = notional / entry_price
                cash -= notional

                # Adaptive targets basati su target Alpha
                target_dist = (target_price - entry_price) / entry_price * 100

                positions[ticker] = {
                    "entry_price": entry_price,
                    "shares": shares,
                    "initial_shares": shares,
                    "sl": stop_price,
                    "tp": target_price,  # per modalità semplice
                    "t1_pct": round(target_dist * t1_ratio, 2),
                    "t2_pct": round(target_dist * t2_ratio, 2),
                    "t3_pct": round(target_dist * t3_ratio, 2),
                    "last_target_hit": 0,
                    "entry_date": date,
                    "entry_index": backtest_date_index.get(date, 0),
                    "confluence": conf,
                    "setup": setup,
                    "last_price": entry_price,
                    "regime": regime_name,
                    "regime_multiplier": regime_multiplier,
                    "dps_multiplier": dps_multiplier,
                    "kelly_multiplier": kelly_multiplier,
                    "channel": channel,
                    "risk_reward": risk_reward,
                    "confluence_before_sector": confluence_before_sector,
                    "sector_adjustment": sector_adjustment,
                    "sector_rank": sector_signal.get("rank"),
                    "sector_relative_return_pct": sector_signal.get("relative_return_pct", 0),
                    "sector_acceleration_20d": sector_signal.get("acceleration_20d", 0),
                }
                structure = max_structure.pop(ticker, None) if channel == "MAX" else None
                if structure:
                    positions[ticker]["t1_pct"] = structure["t1_pct"]
                    positions[ticker]["t2_pct"] = structure.get("t2_pct")
                    positions[ticker]["t3_pct"] = structure.get("t3_pct")
                    if structure.get("moon_pct"):
                        positions[ticker]["moon_pct"] = structure["moon_pct"]
                    positions[ticker]["target_source"] = "structure"
                position_channels[(ticker, date)] = channel
                if channel == "TREND":
                    trend_entries += 1
                positions[ticker]["sector"] = ticker_to_sector.get(ticker, "")
                if channel == "MAX":
                    max_stats["entries"] += 1
                    max_stats["entries_by_status"][setup] = max_stats["entries_by_status"].get(setup, 0) + 1
                sector_intelligence_entries[(ticker, date)] = {
                    "confluence_before_sector": confluence_before_sector,
                    "sector_adjustment": sector_adjustment,
                    "sector_rank": sector_signal.get("rank"),
                    "sector_relative_return_pct": sector_signal.get("relative_return_pct", 0),
                    "sector_acceleration_20d": sector_signal.get("acceleration_20d", 0),
                    "promoted": confluence_before_sector < min_confluence <= conf,
                }

        if park_cash_in_spy and regime_today == "BULL" and last_spy_close:
            equity_estimate = cash + sum(
                p.get("last_price", p["entry_price"]) * p["shares"] for p in positions.values()
            )
            reserve = equity_estimate * (min_cash_reserve_pct / 100)
            parkable = cash - reserve
            if parkable > 100:
                park_shares = parkable / last_spy_close
                cash -= parkable
                park_buys += 1

        # ===== 3. EQUITY =====
        positions_value = 0
        for ticker, pos in positions.items():
            bar = _bar_on(ticker_series, ticker_bars, ticker, date)
            if bar:
                positions_value += bar["c"] * pos["shares"]
                pos["last_price"] = bar["c"]
            else:
                positions_value += pos.get("last_price", pos["entry_price"]) * pos["shares"]
        # 🆕 Valore della posizione SPY del crash deploy (a fette)
        spy_deploy_value = 0
        if spy_position is not None and spy_position.get("shares", 0) > 0 and date in spy_close_by_date:
            spy_deploy_value = spy_position["shares"] * spy_closes_ordered[spy_close_by_date[date] - 1]

        park_value = park_shares * last_spy_close if park_shares > 0 and last_spy_close else 0.0
        core_value = core_shares * last_spy_close if core_shares > 0 and last_spy_close else 0.0
        qqq_bar_now = _bar_on(ticker_series, ticker_bars, "QQQ", date)
        qqq_value = qqq_shares * qqq_bar_now["c"] if qqq_shares > 0 and qqq_bar_now else 0.0
        if park_value > 0:
            park_days += 1
        total_equity = cash + positions_value + crash_reserve + spy_deploy_value + park_value + core_value + qqq_value
        invested_value = positions_value + spy_deploy_value + park_value + core_value + qqq_value
        park_value_samples.append(park_value / total_equity * 100 if total_equity > 0 else 0)
        equity_curve.append({
            "date": date,
            "equity": round(total_equity, 2),
            "cash": round(cash + crash_reserve, 2),
            "invested_value": round(invested_value, 2),
            "invested_pct": round(invested_value / total_equity * 100, 2) if total_equity > 0 else 0,
        })

    if park_shares > 0 and last_spy_close:
        cash += park_shares * last_spy_close
        park_shares = 0.0
    core_final_value = core_shares * spy_closes_ordered[-1] if core_shares > 0 and spy_closes_ordered else 0.0
    cash += core_final_value
    qqq_last = _bar_on(ticker_series, ticker_bars, "QQQ", backtest_dates[-1])
    qqq_final = qqq_shares * qqq_last["c"] if qqq_shares > 0 and qqq_last else 0.0
    cash += qqq_final

    # Chiudi posizioni residue
    last_date = backtest_dates[-1]
    for ticker, pos in positions.items():
        bar = _bar_on(ticker_series, ticker_bars, ticker, last_date)
        exit_price = bar["c"] if bar else pos.get("last_price", pos["entry_price"])
        pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
        pnl_d = (exit_price - pos["entry_price"]) * pos["shares"]
        trades.append({
            "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": last_date,
            "entry_price": round(pos["entry_price"], 2), "exit_price": round(exit_price, 2),
            "shares": pos["shares"], "initial_shares": pos["initial_shares"],
            "pnl_pct": round(pnl_pct, 2), "pnl_dollar": round(pnl_d, 2),
            "reason": "END_OF_BACKTEST",
        })

    # 🆕 Chiudi la fetta SPY residua (il 20% long-term) a fine backtest
    if spy_position and spy_position.get("shares", 0) > 0 and spy_closes_ordered:
        final_spy = spy_closes_ordered[-1]
        exit_val = spy_position["shares"] * final_spy
        cash += exit_val
        crash_cash_out += exit_val
        inv = spy_position["invested"]
        pnl_spy = (exit_val - inv) / inv * 100 if inv > 0 else 0
        crash_deploy_events.append(
            {"date": backtest_dates[-1], "action": "EXIT_SPY_FINAL",
             "pnl_pct": round(pnl_spy, 2), "value": round(exit_val, 2)})
        spy_position = None
        # ricalcola l'ultimo punto equity col cash aggiornato
        if equity_curve:
            equity_curve[-1]["equity"] = round(cash + sum(
                ((_bar_on(ticker_series, ticker_bars, tk, backtest_dates[-1]) or {}).get("c",
                      p.get("last_price", p["entry_price"])) * p["shares"])
                for tk, p in positions.items()
            ), 2) if positions else round(cash, 2)

    exit_record_metrics = _calc_metrics(equity_curve, trades)
    position_trades = _aggregate_positions(trades)
    for position in position_trades:
        position.update(sector_intelligence_entries.get((position.get("ticker"), position.get("entry_date")), {}))
    promoted_positions = [position for position in position_trades if position.get("promoted")]
    promoted_wins = [position for position in promoted_positions if position.get("pnl_dollar", 0) > 0]
    promoted_profit = sum(position.get("pnl_dollar", 0) for position in promoted_wins)
    promoted_loss = abs(sum(position.get("pnl_dollar", 0) for position in promoted_positions if position.get("pnl_dollar", 0) <= 0))
    sector_intelligence_stats = {
        "enabled": use_sector_intelligence,
        "signals_promoted": sector_intelligence_promoted,
        "signals_penalized_out": sector_intelligence_penalized_out,
        "promoted_positions": len(promoted_positions),
        "promoted_win_rate": round(len(promoted_wins) / len(promoted_positions) * 100, 1) if promoted_positions else 0,
        "promoted_profit_factor": round(promoted_profit / promoted_loss, 2) if promoted_loss > 0 else (999 if promoted_profit > 0 else 0),
        "promoted_pnl_dollar": round(sum(position.get("pnl_dollar", 0) for position in promoted_positions), 2),
    }
    for position in position_trades:
        position["channel"] = position_channels.get((position.get("ticker"), position.get("entry_date")), "ALPHA")
    channel_metrics = {
        channel_name: _calc_position_metrics([p for p in position_trades if p.get("channel") == channel_name])
        for channel_name in ("ALPHA", "TREND", "MAX", "LEAD")
    }
    for channel_name in ("ALPHA", "TREND", "MAX", "LEAD"):
        channel_metrics[channel_name]["pnl_dollar"] = round(sum(
            p.get("pnl_dollar", 0) for p in position_trades if p.get("channel") == channel_name
        ), 2)
    position_metrics = _calc_position_metrics(position_trades)
    apm_position_stats = _calc_apm_position_stats(position_trades)
    metrics = {
        **exit_record_metrics,
        "win_rate": position_metrics["win_rate"],
        "profit_factor": position_metrics["profit_factor"],
        "avg_win_pct": position_metrics["avg_win_pct"],
        "avg_loss_pct": position_metrics["avg_loss_pct"],
        "expectancy_pct": position_metrics["expectancy_pct"],
        "total_trades": position_metrics["total_positions"],
        "wins": position_metrics["wins"],
        "losses": position_metrics["losses"],
    }

    # SPY benchmark + curva allineata all'equity + correlazione
    spy_return = 0
    spy_sharpe = 0
    spy_max_dd = 0
    qqq_return = 0
    qqq_sharpe = 0
    qqq_max_dd = 0
    beta = 0
    correlation = 0
    aligned_days = 0
    spy_doc = await db.stock_bars.find_one({"ticker": "SPY"})
    if spy_doc:
        spy_bars = spy_doc.get("bars", [])
        bt_date_set = set(backtest_dates)
        spy_slice = [b for b in spy_bars if b["date"] in bt_date_set]
        spy_slice.sort(key=lambda x: x["date"])
        if len(spy_slice) >= 2:
            spy_start = spy_slice[0]["c"]
            spy_return = (spy_slice[-1]["c"] - spy_start) / spy_start * 100
            spy_curve = [{"equity": b["c"]} for b in spy_slice]
            spy_risk = _calc_metrics(spy_curve, [])
            spy_sharpe = spy_risk.get("sharpe_ratio", 0)
            spy_max_dd = spy_risk.get("max_drawdown_pct", 0)
            spy_by_date = {b["date"]: b["c"] for b in spy_slice}

            # 🆕 v2.1 — Attacca il valore SPY (in $ dallo stesso start capitale)
            # a OGNI punto dell'equity_curve, così il downsample è allineato.
            for pt in equity_curve:
                sc = spy_by_date.get(pt["date"])
                if sc is not None:
                    pt["spy_equity"] = round(starting_capital * (sc / spy_start), 2)
                else:
                    pt["spy_equity"] = None

    qqq_doc = await db.stock_bars.find_one({"ticker": "QQQ"})
    if qqq_doc:
        qqq_bars = [bar for bar in qqq_doc.get("bars", []) if bar["date"] in set(backtest_dates)]
        qqq_bars.sort(key=lambda bar: bar["date"])
        if len(qqq_bars) >= 2:
            qqq_start = qqq_bars[0]["c"]
            qqq_return = (qqq_bars[-1]["c"] - qqq_start) / qqq_start * 100
            qqq_risk = _calc_metrics([{"equity": bar["c"]} for bar in qqq_bars], [])
            qqq_sharpe = qqq_risk.get("sharpe_ratio", 0)
            qqq_max_dd = qqq_risk.get("max_drawdown_pct", 0)
            qqq_by_date = {bar["date"]: bar["c"] for bar in qqq_bars}
            for pt in equity_curve:
                qc = qqq_by_date.get(pt["date"])
                pt["qqq_equity"] = round(starting_capital * (qc / qqq_start), 2) if qc is not None else None

            # Beta + correlazione sui rendimenti giornalieri (difensivo)
            try:
                eq_map = {e["date"]: e["equity"] for e in equity_curve}
                common_dates = sorted(set(eq_map.keys()) & set(spy_by_date.keys()))
                _ = common_dates  # (nomi invariati sotto)
                aligned_days = len(common_dates)
                if len(common_dates) >= 5:
                    eq_rets = []
                    spy_rets = []
                    for i in range(1, len(common_dates)):
                        d0, d1 = common_dates[i - 1], common_dates[i]
                        e0 = eq_map[d0]
                        s0 = spy_by_date[d0]
                        eq_r = (eq_map[d1] - e0) / e0 if e0 else 0
                        spy_r = (spy_by_date[d1] - s0) / s0 if s0 else 0
                        eq_rets.append(eq_r)
                        spy_rets.append(spy_r)
                    if len(eq_rets) >= 2 and len(eq_rets) == len(spy_rets):
                        eq_arr = np.array(eq_rets, dtype=float)
                        spy_arr = np.array(spy_rets, dtype=float)
                        spy_var = float(np.var(spy_arr))
                        if spy_var > 1e-12:
                            cov = float(np.cov(eq_arr, spy_arr, ddof=0)[0][1])
                            beta = round(cov / spy_var, 2)
                        std_prod = float(np.std(eq_arr) * np.std(spy_arr))
                        if std_prod > 1e-12:
                            corr = float(np.corrcoef(eq_arr, spy_arr)[0][1])
                            correlation = round(corr, 2)
            except Exception as e:
                print(f"  Beta/correlation calc error: {e}")
                beta = 0
                correlation = 0

    average_invested_pct = round(float(np.mean([
        point.get("invested_pct", 0) for point in equity_curve
    ])), 2) if equity_curve else 0
    average_cash_pct = round(100 - average_invested_pct, 2)

    return {
        "data_coverage": data_coverage,
        "config": {
            "days": days,
            "min_confluence": min_confluence,
            "max_positions": max_positions,
            "position_size_pct": position_size_pct,
            "use_apm": use_apm,
            "t1_ratio": t1_ratio,
            "t2_ratio": t2_ratio,
            "t3_ratio": t3_ratio,
            "t1_size_pct": t1_size_pct,
            "t2_size_pct": t2_size_pct,
            "t3_size_pct": t3_size_pct,
            "floor_t1_pct": floor_t1_pct,
            "floor_t2_pct": floor_t2_pct,
            "floor_t3_pct": floor_t3_pct,
            "min_holding_days": min_holding_days,
            "use_mtf": use_mtf,
            "use_momentum": use_momentum,
            "use_sector_bottom": use_sector_bottom,
            "use_crash_deploy": use_crash_deploy,
            "use_rotation": use_rotation,
            "use_sector_intelligence": use_sector_intelligence,
            "use_dynamic_sizing": use_dynamic_sizing,
            "use_apm_exit_proxy": use_apm_exit_proxy,
            "use_trend_leadership": use_trend_leadership,
            "park_cash_in_spy": park_cash_in_spy,
            "trend_max_per_sector": trend_max_per_sector,
            "trend_max_from_high_pct": trend_max_from_high_pct,
            "trend_max_rsi": trend_max_rsi,
            "trend_rs_lookback": trend_params["rs_lookback"],
            "trend_slots": trend_slots,
            "core_spy_pct": core_spy_pct,
            "core_qqq_pct": core_qqq_pct,
            "core_qqq_pnl": round(qqq_final - qqq_invested, 2),
            "use_max_strategy": use_max_strategy,
            "use_alpha": use_alpha,
            "use_leadership": use_leadership,
            "use_bottom_entry": use_bottom_entry,
            "lead_slots": lead_slots,
            "max_slots": max_slots,
            "max_stop_cap_pct": max_stop_cap_pct,
            "max_cycle_filter": max_cycle_filter,
            "max_upper_position_pct": max_upper_position_pct,
            "max_upper_prior_advance_pct": max_upper_prior_advance_pct,
            "max_allow_rounding_exemption": max_allow_rounding_exemption,
            "max_min_headroom_atr": max_min_headroom_atr,
            "risk_pct_per_trade": risk_pct_per_trade,
            "max_position_pct": max_position_pct,
            "min_cash_reserve_pct": min_cash_reserve_pct,
            "starting_capital": starting_capital,
        },
        "metrics": metrics,
        "position_metrics": position_metrics,
        "exit_record_metrics": {
            "exit_records": len(trades),
            "win_rate": exit_record_metrics.get("win_rate", 0),
            "profit_factor": exit_record_metrics.get("profit_factor", 0),
        },
        "validation_notes": [
            "La rotazione settoriale e' disattivata di default: resta un test informativo.",
            "APM_EXIT_PROXY usa solo indicatori point-in-time; non usa ML storico per evitare look-ahead bias.",
            "Trend Leadership: regime SPY non BEAR, weekly BULL, prezzo sopra EMA20>EMA50, entro la distanza massima dal massimo, forza relativa positiva vs SPY sul lookback, RSI massimo, no gap oltre 8%, no estensione oltre 2 ATR da EMA20; uscita sotto EMA50.",
            "Parcheggio SPY: solo in regime BULL point-in-time, liquidita' oltre la riserva minima, ribilanciato ogni giorno alla chiusura senza costi di transazione.",
            "DPS usa ML neutrale 50 finche' non saranno disponibili snapshot ML storici.",
            "Il backtest usa barre daily: il minimum holding di 24 ore equivale a 1 giorno di borsa.",
            "Universo: solo i ticker della collection assets; SPY ed ETF settoriali sono solo riferimento e non vengono tradati.",
            "Core SPY: quota fissa acquistata il primo giorno e tenuta fino alla fine, senza ribilanciamento.",
            "Survivorship bias: l'universo e' quello attuale, i titoli usciti dall'indice non sono inclusi.",
            "Max Strategy: segnali point-in-time, solo daily. I target non hanno un ruolo fisso: sul grafico di quel titolo, quel giorno, si prendono nodi di volume, gap aperti e swing dalla parte del trade, dal più vicino al più lontano. 30/30/25 sulla posizione iniziale, il resto sull'ultimo livello.",
        ],
        "benchmark": {
            "spy_return_pct": round(spy_return, 2),
            "qqq_return_pct": round(qqq_return, 2),
            "alpha": round(metrics.get("total_return_pct", 0) - spy_return, 2),
            "alpha_vs_qqq": round(metrics.get("total_return_pct", 0) - qqq_return, 2),
            "qqq_sharpe": qqq_sharpe,
            "qqq_max_drawdown_pct": qqq_max_dd,
            "spy_sharpe": spy_sharpe,
            "spy_max_drawdown_pct": spy_max_dd,
            "sharpe_vs_spy": round(metrics.get("sharpe_ratio", 0) - spy_sharpe, 2),
            "drawdown_vs_spy": round(spy_max_dd - metrics.get("max_drawdown_pct", 0), 2),
            "beta": beta,
            "correlation": correlation,
            "aligned_days": aligned_days,
            "average_invested_pct": average_invested_pct,
            "average_cash_pct": average_cash_pct,
        },
        "apm_stats": {
            "scale_out_events": scale_out_events,
            "apm_enabled": use_apm,
            "apm_exit_proxy_events": apm_exit_proxy_events,
            **apm_position_stats,
        },
        "sector_intelligence_stats": sector_intelligence_stats,
        "sector_breakdown": _sector_breakdown(trades, ticker_to_sector, ticker_bars, backtest_dates),
        "sector_study": _sector_study(ticker_bars, ticker_to_sector, date_idx_map, backtest_dates, trades),
        "channel_metrics": channel_metrics,
        "max_stats": max_stats,
        "core_stats": {
            "core_spy_pct": core_spy_pct,
            "core_qqq_pct": core_qqq_pct,
            "core_qqq_pnl": round(qqq_final - qqq_invested, 2),
            "core_invested": round(core_invested, 2),
            "core_final_value": round(core_final_value, 2),
            "core_pnl_dollar": round(core_final_value - core_invested, 2),
        },
        "crash_stats": {
            "enabled": use_crash_deploy,
            "spy_bought": round(crash_cash_in, 2),
            "spy_sold": round(crash_cash_out, 2),
            "spy_pnl_dollar": round(crash_cash_out - crash_cash_in, 2),
            "swing_capital_freed": round(crash_freed_swing, 2),
            "deploy_events": sum(1 for e in crash_deploy_events if str(e.get("action", "")).startswith("DEPLOY")),
        },
        "trend_stats": {
            "enabled": use_trend_leadership,
            "active_days": trend_signal_days,
            "candidates_total": trend_candidates_total,
            "entries": trend_entries,
            "sector_blocked": trend_sector_blocked,
            "trend_exit_ema50": trend_exit_events,
        },
        "park_stats": {
            "enabled": park_cash_in_spy,
            "parked_days": park_days,
            "park_rebalances": park_buys,
            "avg_parked_pct": round(float(np.mean(park_value_samples)), 2) if park_value_samples else 0,
        },
        "sizing_stats": {
            "enabled": use_dynamic_sizing,
            "avg_effective_size_pct": round(float(np.mean(sizing_samples)), 2) if sizing_samples else position_size_pct,
            "avg_regime_multiplier": round(float(np.mean(regime_samples)), 3) if regime_samples else 1.0,
            "avg_dps_multiplier": round(float(np.mean(dps_samples)), 3) if dps_samples else 1.0,
            "avg_kelly_multiplier": round(float(np.mean(kelly_samples)), 3) if kelly_samples else 1.0,
            "blocked_cash": sizing_blocked_cash,
            "blocked_risk": sizing_blocked_risk,
            "kelly_closed_positions": len(closed_position_returns),
            "ml_proxy_score": 50,
        },
        "mtf_debug": mtf_debug,
        "config_use_mtf": use_mtf,
        "config_use_sector_bottom": use_sector_bottom,
        "sector_bottom_hits": sector_bottom_hits,
        "config_use_crash_deploy": use_crash_deploy,
        "crash_deploy_events": crash_deploy_events,
        "config_use_rotation": use_rotation,
        "rotation_hits": rotation_hits,
        "equity_curve": equity_curve[::max(1, len(equity_curve) // 100)],
        "trades": sorted(trades, key=lambda x: x["exit_date"], reverse=True)[:60],
        "position_trades": sorted(
            position_trades,
            key=lambda x: str(x.get("exit_date", "")),
            reverse=True,
        )[:60],
        "total_trades": len(position_trades),
        "total_exit_records": len(trades),
        "period": {
            "start": backtest_dates[0] if backtest_dates else "",
            "end": backtest_dates[-1] if backtest_dates else "",
        },
    }
