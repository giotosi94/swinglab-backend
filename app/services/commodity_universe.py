"""
Commodity / metals universe for SwingLab.

Alpaca equity accounts trade metal exposure via ETFs (not physical/futures).
Sleeve is risk-managed in RiskManager via max_metals_pct (default 10%).
"""

METALS_TICKERS = ("GLD", "SLV")

METALS_META = {
    "GLD": {"name": "SPDR Gold Shares", "metal": "gold"},
    "SLV": {"name": "iShares Silver Trust", "metal": "silver"},
}

SECTOR_CODE = "METALS"


def is_metals_ticker(ticker: str) -> bool:
    return (ticker or "").upper() in METALS_TICKERS


def metals_tickers() -> list:
    return list(METALS_TICKERS)
