"""Refresh GLD/SLV into assets with sector_code=METALS.

Also provides install_metals_auto_refresh() to run after every stocks refresh.
"""
from datetime import datetime
from app.services.commodity_universe import METALS_TICKERS, METALS_META, SECTOR_CODE
from app.services.stock_search import search_and_analyze_stock
from app.db.mongodb import get_db

_HOOKED = False


async def refresh_metals() -> dict:
    """Fetch+analyze GLD/SLV and tag as METALS. Safe to call after every stocks refresh."""
    db = get_db()
    results = {}
    for ticker in METALS_TICKERS:
        try:
            doc = await search_and_analyze_stock(ticker)
            if not doc or doc.get("error"):
                results[ticker] = {"status": "error", "detail": str(doc)}
                continue
            await db.assets.update_one(
                {"ticker": ticker},
                {"$set": {
                    "sector_code": SECTOR_CODE,
                    "name": METALS_META.get(ticker, {}).get("name", ticker),
                    "asset_class": "commodity_etf",
                    "metal": METALS_META.get(ticker, {}).get("metal"),
                    "updated_at": datetime.utcnow(),
                }},
                upsert=False,
            )
            results[ticker] = {
                "status": "ok",
                "price": doc.get("price"),
                "setup_score": doc.get("setup_score"),
            }
        except Exception as e:
            results[ticker] = {"status": "error", "error": str(e)}
    return results


def install_metals_auto_refresh():
    """Wrap data_fetcher.fetch_and_analyze_stocks so GLD/SLV refresh with the universe."""
    global _HOOKED
    if _HOOKED:
        return
    import app.services.data_fetcher as df

    original = df.fetch_and_analyze_stocks

    async def _wrapped(*args, **kwargs):
        result = await original(*args, **kwargs)
        try:
            metals = await refresh_metals()
            print(f"[METALS] auto-refresh after stocks: {metals}")
        except Exception as e:
            print(f"[METALS] auto-refresh error: {e}")
        return result

    df.fetch_and_analyze_stocks = _wrapped
    _HOOKED = True
