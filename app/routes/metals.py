"""
Metals (GLD / SLV) helpers.

- GET  /api/metals/status  — sleeve + positions
- GET  /api/metals/seed    — open in browser to refresh GLD/SLV
- POST /api/metals/seed    — same, for scripts/cron

Automatic refresh also runs at the end of every stocks pipeline.
"""
from fastapi import APIRouter
from datetime import datetime

from app.services.commodity_universe import METALS_TICKERS, METALS_META, SECTOR_CODE
from app.services.metals_refresh import refresh_metals
from app.db.mongodb import get_db
from app.services.alpaca_trader import get_positions, get_account

router = APIRouter(prefix="/api/metals", tags=["metals"])


@router.get("/status")
async def metals_status():
    db = get_db()
    assets = await db.assets.find(
        {"ticker": {"$in": list(METALS_TICKERS)}},
        {"ticker": 1, "name": 1, "price": 1, "setup_score": 1, "sector_code": 1, "data_status": 1},
    ).to_list(10)
    for asset in assets:
        asset.pop("_id", None)

    account = await get_account() or {}
    equity = float(account.get("equity", 0) or 0)
    positions = await get_positions() or []
    metals_positions = [p for p in positions if p.get("symbol") in METALS_TICKERS]
    metals_mv = sum(abs(float(p.get("market_value") or 0)) for p in metals_positions)
    metals_pct = (metals_mv / equity * 100) if equity > 0 else 0.0

    params_doc = await db.agent_memory_risk_manager.find_one({"_id": "params"}) or {}
    max_metals_pct = float(params_doc.get("max_metals_pct", 10.0))

    return {
        "tickers": list(METALS_TICKERS),
        "meta": METALS_META,
        "sector_code": SECTOR_CODE,
        "assets_in_db": assets,
        "positions": [
            {
                "symbol": p.get("symbol"),
                "qty": p.get("qty"),
                "market_value": p.get("market_value"),
                "unrealized_plpc": p.get("unrealized_plpc"),
            }
            for p in metals_positions
        ],
        "sleeve": {
            "metals_mv": round(metals_mv, 2),
            "equity": round(equity, 2),
            "metals_pct": round(metals_pct, 2),
            "max_metals_pct": max_metals_pct,
            "room_pct": round(max(0.0, max_metals_pct - metals_pct), 2),
        },
        "checked_at": datetime.utcnow().isoformat(),
    }


async def _seed_response():
    results = await refresh_metals()
    return {
        "message": "Metals seed completed",
        "results": results,
        "note": "RiskManager enforces max 10% equity on GLD+SLV combined. Auto-refresh runs with stocks pipeline.",
        "seeded_at": datetime.utcnow().isoformat(),
    }


@router.get("/seed")
async def seed_metals_get():
    """Apri questo link nel browser per aggiornare GLD/SLV."""
    return await _seed_response()


@router.post("/seed")
async def seed_metals_post():
    return await _seed_response()
