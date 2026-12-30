"""Live index tape from CME futures. Yahoo chart endpoint, no key.

ES proxies SPY, NQ proxies QQQ. RSP has no overnight future: its POC is cash.
The tape feeds the regime. The daily bars still own the structure.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import httpx

ET = ZoneInfo("America/New_York")

FUTURES = {
    "ES": "ES=F",
    "NQ": "NQ=F",
    "RTY": "RTY=F",
    "ZN": "ZN=F",
    "CL": "CL=F",
    "DX": "DX-Y.NYB",
    "GC": "GC=F",
    "SI": "SI=F",
}


async def fetch_futures(symbols=None) -> dict:
    wanted = symbols or list(FUTURES)
    out = {}
    async with httpx.AsyncClient(timeout=8, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for label in wanted:
            yahoo = FUTURES.get(label)
            if not yahoo:
                continue
            from urllib.parse import quote
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(yahoo, safe='=')}?interval=1m&range=5d"
            try:
                response = await client.get(url)
                if response.status_code != 200:
                    continue
                meta = response.json()["chart"]["result"][0]["meta"]
            except Exception:
                continue
            price = meta.get("regularMarketPrice")
            previous = meta.get("chartPreviousClose")
            stamp = meta.get("regularMarketTime")
            if not price or not previous:
                continue
            change_pct = (float(price) - float(previous)) / float(previous) * 100
            trade_dt = datetime.fromtimestamp(int(stamp), timezone.utc) if stamp else None
            out[label] = {
                "symbol": label,
                "yahoo": yahoo,
                "price": round(float(price), 2),
                "prev_close": round(float(previous), 2),
                "change_pct": round(change_pct, 2),
                "trade_time": trade_dt.isoformat() if trade_dt else None,
                "trade_time_et": trade_dt.astimezone(ET).strftime("%H:%M ET") if trade_dt else None,
                "source": "yahoo_futures",
                "stale": False,
            }
    return out


def volume_profile(bars, bins=48):
    """Distribute each bar's volume across its high-low range. Returns POC, VAH, VAL."""
    usable = [b for b in bars if b.get("h") and b.get("l") and b.get("v")]
    if len(usable) < 20:
        return None
    low = min(float(b["l"]) for b in usable)
    high = max(float(b["h"]) for b in usable)
    if high <= low:
        return None
    step = (high - low) / bins
    volumes = [0.0] * bins
    for bar in usable:
        start = max(0, min(bins - 1, int((float(bar["l"]) - low) / step)))
        end = max(0, min(bins - 1, int((float(bar["h"]) - low) / step)))
        if end < start:
            start, end = end, start
        share = float(bar["v"]) / (end - start + 1)
        for index in range(start, end + 1):
            volumes[index] += share
    total = sum(volumes)
    if total <= 0:
        return None
    poc_index = max(range(bins), key=lambda i: volumes[i])
    # Value area: expand from the POC until 70% of the volume is inside.
    included = {poc_index}
    covered = volumes[poc_index]
    left, right = poc_index - 1, poc_index + 1
    while covered / total < 0.70 and (left >= 0 or right < bins):
        left_vol = volumes[left] if left >= 0 else -1
        right_vol = volumes[right] if right < bins else -1
        if right_vol >= left_vol:
            included.add(right)
            covered += volumes[right]
            right += 1
        else:
            included.add(left)
            covered += volumes[left]
            left -= 1
    return {
        "poc": round(low + (poc_index + 0.5) * step, 2),
        "vah": round(low + (max(included) + 1) * step, 2),
        "val": round(low + min(included) * step, 2),
    }


def against_poc(price, profile):
    if not price or not profile or not profile.get("poc"):
        return None
    poc = float(profile["poc"])
    distance = (float(price) - poc) / poc * 100
    if float(price) >= poc:
        side = "sopra"
    else:
        side = "sotto"
    return {
        "poc": profile["poc"],
        "vah": profile["vah"],
        "val": profile["val"],
        "price": round(float(price), 2),
        "distance_pct": round(distance, 2),
        "side": side,
    }
