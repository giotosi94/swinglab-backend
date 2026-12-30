"""Live index tape from CME futures. Yahoo chart endpoint, no key.

ES proxies SPY, NQ proxies QQQ. Used only for the live tape and the
intraday move. The regime stays on closed daily bars.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import httpx

ET = ZoneInfo("America/New_York")

FUTURES = {
    "ES": "ES=F",
    "NQ": "NQ=F",
}


async def fetch_futures(symbols=None) -> dict:
    wanted = symbols or list(FUTURES)
    out = {}
    async with httpx.AsyncClient(timeout=8, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for label in wanted:
            yahoo = FUTURES.get(label)
            if not yahoo:
                continue
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo}?interval=1m&range=5d"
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
