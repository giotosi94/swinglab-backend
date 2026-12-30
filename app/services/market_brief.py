"""
Market Brief
============
Analisi di mercato dedicata: SPY / QQQ / RSP / IWM, Mag 7, 11 settori.
Separato dal Desk Brief operativo.

- Snapshot da MongoDB (assets + sectors + brain)
- LLM (Gemini → Groq → Cerebras) con sezioni chiare
- Fallback strutturato se gli LLM non rispondono
- Cache via fingerprint (non rigenera se i numeri non cambiano)
"""
from datetime import datetime
from app.db.mongodb import get_db
from app.services.llm_service import llm_ask, llm_available
from app.agents.shared_brain import brain

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]
INDICES = ["SPY", "QQQ", "RSP", "IWM", "DIA"]
SECTOR_CODES = [
    "XLK", "XLF", "XLV", "XLI", "XLY",
    "XLP", "XLE", "XLU", "XLB", "XLRE", "XLC",
]
SECTOR_NAMES = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLE": "Energy",
    "XLU": "Utilities",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
}

MAX_AGE_HOURS = 6

SYSTEM_PROMPT = """Sei un analista di mercato senior (US equities, swing).

Scrivi in italiano, tono professionale e diretto.

Struttura obbligatoria (usa titoli di sezione, puoi usare punti):
1. Intraday — ES S&P, NQ Nasdaq, RTY Russell, ZN tassi, CL petrolio, DX dollaro, GC oro, SI argento. Dove sono rispetto al POC. Dollaro e petrolio sopra il POC sono un freno per le azioni. ZN sopra il POC è tassi più bassi, di supporto. RSP è equal weight e non ha il future.
2. Indici cash — SPY, QQQ, RSP, IWM. Concentrazione (SPY batte RSP) o partecipazione ampia.
3. Metalli ed ETF settoriali — oro e argento prima, poi chi è forte e chi è debole tra XLK XLF XLV XLI XLY XLP XLE XLU XLB XLRE XLC.
4. Mag 7 — chi guida e chi frena.
5. Sintesi — bias e cosa guardare all'apertura o nella seduta.

Regole:
- 180–280 parole. Non superare 280.
- Solo fatti presenti nel contesto. Non inventare numeri.
- ES, NQ, RTY sopra il POC sono forza per le azioni. Sotto sono debolezza.
- ZN sopra il POC è tassi più bassi, di supporto. Sotto è un freno.
- DX e CL sopra il POC sono un freno per le azioni. Non chiamarli forza.
- Non chiamare niente breakout. Solo posizione rispetto al POC.
- Niente disclaimers, niente "come AI".
- Chiudi con una frase completa.
"""


def _pct(v):
    try:
        return round(float(v), 2)
    except Exception:
        return None


def _fmt_pct(v):
    p = _pct(v)
    if p is None:
        return "N/D"
    return f"{p:+.1f}%"


def fingerprint(snapshot: dict) -> str:
    parts = [
        snapshot.get("regime") or "",
        str(snapshot.get("breadth_pct") or ""),
        str(snapshot.get("leadership") or ""),
    ]
    for key in ("indices", "mag7"):
        items = snapshot.get(key) or []
        parts.append(",".join(
            f"{i.get('ticker')}:{i.get('change_pct')}" for i in items[:8]
        ))
    sectors = snapshot.get("sectors") or []
    parts.append(",".join(
        f"{s.get('code')}:{s.get('change_pct')}" for s in sectors[:11]
    ))
    parts.append(",".join(
        f"{item.get('name')}:{item.get('side')}:{item.get('distance_pct')}"
        for item in (snapshot.get("tape") or [])
    ))
    return "|".join(parts)


async def build_market_snapshot() -> dict:
    db = get_db()
    market = await brain.get_market() or {}

    wanted = list(set(INDICES + MAG7))
    docs = await db.assets.find(
        {"ticker": {"$in": wanted}},
        {"ticker": 1, "price": 1, "change_pct": 1, "name": 1},
    ).to_list(30)
    by_ticker = {d.get("ticker"): d for d in docs}

    def pack(tickers):
        out = []
        for t in tickers:
            d = by_ticker.get(t) or {}
            out.append({
                "ticker": t,
                "price": d.get("price"),
                "change_pct": _pct(d.get("change_pct")),
                "name": d.get("name") or t,
            })
        return out

    sector_docs = await db.sectors.find(
        {"code": {"$in": SECTOR_CODES}}
    ).to_list(20)
    sector_by_code = {d.get("code"): d for d in sector_docs}

    etf_docs = await db.assets.find(
        {"ticker": {"$in": SECTOR_CODES}},
        {"ticker": 1, "change_pct": 1, "price": 1},
    ).to_list(20)
    etf_by_ticker = {d.get("ticker"): d for d in etf_docs}

    sectors = []
    for code in SECTOR_CODES:
        sdoc = sector_by_code.get(code) or {}
        edoc = etf_by_ticker.get(code) or {}
        sectors.append({
            "code": code,
            "name": sdoc.get("name") or SECTOR_NAMES.get(code, code),
            "change_pct": _pct(edoc.get("change_pct") or sdoc.get("change_pct")),
            "strength": _pct(sdoc.get("strength_score")),
            "composite": _pct(sdoc.get("composite_score")),
        })
    sectors.sort(key=lambda x: (x.get("change_pct") is None, -(x.get("change_pct") or 0)))

    from app.services.futures_tape import fetch_futures, volume_profile, against_poc
    futures = await fetch_futures(["ES", "NQ", "RTY", "ZN", "CL", "DX", "GC", "SI"])
    tape = []
    for future, cash in (("ES", "SPY"), ("NQ", "QQQ"), ("RTY", "IWM"), ("ZN", "TLT"), ("CL", "USO"), ("DX", "UUP"), ("GC", "GLD"), ("SI", "SLV"), (None, "RSP")):
        doc = await db.stock_bars.find_one({"ticker": cash}, {"bars": {"$slice": -60}})
        bars = (doc or {}).get("bars") or []
        profile = volume_profile(bars)
        last = float(bars[-1].get("c") or 0) if bars else 0
        quote = futures.get(future) if future else None
        change = (quote or {}).get("change_pct")
        implied = last * (1 + float(change) / 100) if last and change is not None else last
        read = against_poc(implied, profile) or {}
        sign = {"DX": -1, "CL": -1}.get(future or "", 1)
        read.update({
            "name": future or cash,
            "cash": cash,
            "change_pct": change,
            "source": "futures" if change is not None else "cash",
            "meaning": "freno se sopra" if sign < 0 else "supporto se sopra",
        })
        if read.get("poc"):
            tape.append(read)
    from app.services.chart_print import volume_story
    stories = {}
    for future, cash in (("ES", "SPY"), ("NQ", "QQQ")):
        doc = await db.stock_bars.find_one({"ticker": cash}, {"bars": {"$slice": -420}})
        story = volume_story((doc or {}).get("bars") or [])
        if story.get("lines"):
            stories[future] = story["lines"]

    return {
        "as_of": datetime.utcnow().isoformat() + "Z",
        "tape": tape,
        "stories": stories,
        "regime": market.get("regime"),
        "regime_detail": market.get("regime_detail"),
        "confidence": market.get("confidence"),
        "exposure_multiplier": market.get("exposure_multiplier"),
        "breadth_pct": market.get("breadth_pct"),
        "volatility": market.get("volatility"),
        "leadership": market.get("leadership"),
        "rotation": market.get("rotation"),
        "focus_sectors": market.get("focus_sectors") or [],
        "avoid_sectors": market.get("avoid_sectors") or [],
        "indices": pack(INDICES),
        "mag7": pack(MAG7),
        "sectors": sectors,
    }


def build_prompt(snapshot: dict) -> str:
    lines = [
        f"Regime: {snapshot.get('regime')} / {snapshot.get('regime_detail')} "
        f"(conf {snapshot.get('confidence')})",
        f"Breadth: {snapshot.get('breadth_pct')}% | Vol: {snapshot.get('volatility')} | "
        f"Leadership: {snapshot.get('leadership')} | Rotazione: {snapshot.get('rotation')}",
    ]
    if snapshot.get("focus_sectors"):
        lines.append("Focus: " + ", ".join(snapshot["focus_sectors"][:5]))
    if snapshot.get("avoid_sectors"):
        lines.append("Evita: " + ", ".join(snapshot["avoid_sectors"][:5]))

    if snapshot.get("tape"):
        lines.append("\nINTRADAY E POC:")
        for item in snapshot["tape"]:
            lines.append(
                f"- {item['name']} ({item['cash']}): {item.get('side')} POC "
                f"{item.get('poc')} di {item.get('distance_pct')}% "
                f"[{item.get('source')}, {item.get('meaning')}"
                + (f", variazione {item.get('change_pct')}%" if item.get("change_pct") is not None else "")
                + "]"
            )
    if snapshot.get("stories"):
        lines.append("\nCOSA STA FACENDO IL PREZZO:")
        for name, story_lines in snapshot["stories"].items():
            for line in story_lines:
                lines.append(f"- {name}: {line}")
    lines.append("\nINDICI CASH (change %):")
    for i in snapshot.get("indices") or []:
        lines.append(f"- {i['ticker']}: {_fmt_pct(i.get('change_pct'))}")

    lines.append("\nMAG 7 (change %):")
    for i in snapshot.get("mag7") or []:
        lines.append(f"- {i['ticker']}: {_fmt_pct(i.get('change_pct'))}")

    lines.append("\nSETTORI (change % / strength):")
    for s in snapshot.get("sectors") or []:
        lines.append(
            f"- {s['code']} {s['name']}: {_fmt_pct(s.get('change_pct'))} "
            f"(str {s.get('strength')})"
        )

    lines.append(
        "\nScrivi il Market Brief con le 5 sezioni richieste. "
        "Prima il nastro intraday e il POC, poi gli ETF. Solo questi numeri."
    )
    return "\n".join(lines)


def build_fallback(snapshot: dict) -> str:
    def line_items(items, key="ticker"):
        return ", ".join(
            f"{i.get(key)} {_fmt_pct(i.get('change_pct'))}" for i in items
        ) or "N/D"

    indices = line_items(snapshot.get("indices") or [])
    mag = line_items(snapshot.get("mag7") or [])
    top = (snapshot.get("sectors") or [])[:4]
    bot = list(reversed(snapshot.get("sectors") or []))[:3]
    top_s = line_items(top, key="code")
    bot_s = line_items(bot, key="code")

    regime = snapshot.get("regime") or "N/D"
    breadth = snapshot.get("breadth_pct")
    leadership = snapshot.get("leadership") or "N/D"

    return (
        f"Indici. {indices}. "
        f"Il confronto SPY vs RSP misura la concentrazione sulle mega cap. "
        f"Mag 7. {mag}. "
        f"Settori in evidenza: {top_s}. Più deboli: {bot_s}. "
        f"Regime {regime}, breadth {breadth}%, leadership {leadership}. "
        f"Sintesi: lettura dai dati di sistema; brief LLM non disponibile in questo ciclo."
    )


async def should_regenerate(snapshot: dict) -> bool:
    db = get_db()
    doc = await db.auto_trader.find_one({"_id": "market_brief"}) or {}
    created = doc.get("created_at")
    if not created:
        return True
    try:
        if isinstance(created, str):
            created = datetime.fromisoformat(created.replace("Z", ""))
        age_h = (datetime.utcnow() - created).total_seconds() / 3600.0
        if age_h >= MAX_AGE_HOURS:
            return True
    except Exception:
        return True
    old_fp = doc.get("fingerprint")
    return old_fp != fingerprint(snapshot)


async def save_market_brief(text: str, snapshot: dict, source: str):
    db = get_db()
    doc = {
        "text": text,
        "source": source,
        "fingerprint": fingerprint(snapshot),
        "snapshot": {
            "regime": snapshot.get("regime"),
            "indices": snapshot.get("indices"),
            "mag7": snapshot.get("mag7"),
            "sectors": [
                {"code": s["code"], "change_pct": s.get("change_pct")} for s in (snapshot.get("sectors") or [])
            ],
        },
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    await db.auto_trader.update_one(
        {"_id": "market_brief"}, {"$set": doc}, upsert=True
    )
    return doc


def generate_market_brief_text(snapshot: dict) -> tuple:
    """Returns (text, source). llm_ask(system, user, max_tokens)."""
    prompt = build_prompt(snapshot)
    if llm_available():
        try:
            text = llm_ask(SYSTEM_PROMPT, prompt, max_tokens=700)
            if text and len(text.strip()) >= 80:
                return text.strip(), "llm"
        except Exception as e:
            print(f"  market_brief LLM error: {e}")
    return build_fallback(snapshot), "fallback"


async def generate_and_save_market_brief(force: bool = False) -> dict:
    snapshot = await build_market_snapshot()
    if not force and not await should_regenerate(snapshot):
        db = get_db()
        existing = await db.auto_trader.find_one({"_id": "market_brief"}) or {}
        return {
            "status": "cached",
            "text": existing.get("text"),
            "source": existing.get("source"),
            "created_at": existing.get("created_at"),
        }

    text, source = generate_market_brief_text(snapshot)
    saved = await save_market_brief(text, snapshot, source)
    return {
        "status": "generated",
        "text": text,
        "source": source,
        "created_at": saved["created_at"],
        "fingerprint": saved["fingerprint"],
    }


async def get_market_brief() -> dict:
    db = get_db()
    doc = await db.auto_trader.find_one({"_id": "market_brief"}) or {}
    return {
        "text": doc.get("text"),
        "source": doc.get("source"),
        "created_at": doc.get("created_at"),
        "snapshot": doc.get("snapshot"),
    }
