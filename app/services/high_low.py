"""High-Low: nuovi massimi meno nuovi minimi sull'universo. Solo calcolo."""
from datetime import datetime
from app.db.mongodb import get_db
from app.services.data_fetcher import SECTOR_STOCKS

LOOKBACK = 252
BOTTOM_BAND = -40  # sotto questo, più minimi che massimi in modo marcato


async def compute_high_low() -> dict:
    db = get_db()
    tickers = sorted({t for ticks in SECTOR_STOCKS.values() for t in ticks})
    docs = await db.stock_bars.find(
        {"ticker": {"$in": tickers}}, {"ticker": 1, "bars": 1}
    ).to_list(len(tickers) + 10)

    highs = lows = counted = 0
    for doc in docs:
        bars = doc.get("bars") or []
        if len(bars) < LOOKBACK + 1:
            continue
        window = bars[-(LOOKBACK + 1):-1]
        today = bars[-1]
        prior_high = max(float(b.get("h") or b.get("high") or b.get("c") or b.get("close") or 0) for b in window)
        prior_low = min(float(b.get("l") or b.get("low") or b.get("c") or b.get("close") or 0) for b in window)
        today_high = float(today.get("h") or today.get("high") or today.get("c") or today.get("close") or 0)
        today_low = float(today.get("l") or today.get("low") or today.get("c") or today.get("close") or 0)
        if today_high <= 0 or prior_high <= 0:
            continue
        counted += 1
        if today_high > prior_high:
            highs += 1
        if today_low < prior_low:
            lows += 1

    hl = highs - lows
    result = {
        "_id": "latest",
        "date": datetime.utcnow().strftime("%Y-%m-%d"),
        "new_highs": highs,
        "new_lows": lows,
        "hl": hl,
        "counted": counted,
        "universe": len(tickers),
        "in_bottom_band": hl <= BOTTOM_BAND,
        "bottom_band": BOTTOM_BAND,
        "computed_at": datetime.utcnow().isoformat(),
    }
    await db.high_low.replace_one({"_id": "latest"}, result, upsert=True)
    return result


async def get_high_low() -> dict:
    db = get_db()
    doc = await db.high_low.find_one({"_id": "latest"}) or {}
    doc.pop("_id", None)
    if not doc.get("hl") and doc.get("hl") != 0:
        series = await db.high_low.find_one({"_id": "series"}) or {}
        points = series.get("series") or []
        if points:
            last = points[-1]
            doc.update({
                "date": last.get("date"),
                "new_highs": last.get("new_highs"),
                "new_lows": last.get("new_lows"),
                "hl": last.get("hl"),
                "counted": last.get("counted"),
                "in_bottom_band": last.get("in_bottom_band"),
                "bottom_band": series.get("bottom_band", BOTTOM_BAND),
                "source": "series",
            })
    settings = await db.app_settings.find_one({"_id": "risk_params"}) or {}
    doc["enabled"] = bool(settings.get("high_low_enabled", False))
    return doc


async def compute_high_low_series(days: int = 180) -> dict:
    """Serie storica per il grafico. Un punto per seduta."""
    db = get_db()
    tickers = sorted({t for ticks in SECTOR_STOCKS.values() for t in ticks})
    docs = await db.stock_bars.find(
        {"ticker": {"$in": tickers}}, {"ticker": 1, "bars": 1}
    ).to_list(len(tickers) + 10)

    # allinea per data
    by_date = {}
    for doc in docs:
        bars = doc.get("bars") or []
        for i, bar in enumerate(bars):
            if i < LOOKBACK:
                continue
            date = str(bar.get("date") or "")[:10]
            if not date:
                continue
            window = bars[i - LOOKBACK:i]
            prior_high = max(float(b.get("h") or b.get("high") or b.get("c") or b.get("close") or 0) for b in window)
            prior_low = min(float(b.get("l") or b.get("low") or b.get("c") or b.get("close") or 0) for b in window)
            today_high = float(bar.get("h") or bar.get("high") or bar.get("c") or bar.get("close") or 0)
            today_low = float(bar.get("l") or bar.get("low") or bar.get("c") or bar.get("close") or 0)
            if today_high <= 0 or prior_high <= 0:
                continue
            bucket = by_date.setdefault(date, {"highs": 0, "lows": 0, "counted": 0})
            bucket["counted"] += 1
            if today_high > prior_high:
                bucket["highs"] += 1
            if today_low < prior_low:
                bucket["lows"] += 1

    series = []
    for date in sorted(by_date)[-days:]:
        bucket = by_date[date]
        hl = bucket["highs"] - bucket["lows"]
        series.append({
            "date": date,
            "hl": hl,
            "new_highs": bucket["highs"],
            "new_lows": bucket["lows"],
            "counted": bucket["counted"],
            "in_bottom_band": hl <= BOTTOM_BAND,
        })
    doc = {"_id": "series", "series": series, "bottom_band": BOTTOM_BAND, "computed_at": datetime.utcnow().isoformat()}
    await db.high_low.replace_one({"_id": "series"}, doc, upsert=True)
    return {"points": len(series), "bottom_band": BOTTOM_BAND}


async def get_high_low_series() -> dict:
    db = get_db()
    doc = await db.high_low.find_one({"_id": "series"}) or {}
    return {"series": doc.get("series") or [], "bottom_band": doc.get("bottom_band", BOTTOM_BAND)}
