import httpx
from datetime import datetime
from app.config import settings
from app.db.mongodb import get_db
from app.services.stock_names import get_stock_name


TELEGRAM_MAX_LEN = 4000  # margin under 4096 hard limit


def _split_message(message: str, max_len: int = TELEGRAM_MAX_LEN):
    """Split long text into Telegram-safe chunks without cutting mid-line when possible."""
    if not message:
        return []
    if len(message) <= max_len:
        return [message]

    chunks = []
    remaining = message
    while remaining:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            break
        # prefer split on newline, then space
        cut = remaining.rfind("\n", 0, max_len)
        if cut < max_len // 3:
            cut = remaining.rfind(" ", 0, max_len)
        if cut < max_len // 3:
            cut = max_len
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    return chunks



async def send_telegram_photo(image_bytes: bytes, caption: str = "", reply_markup: dict = None):
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID or not image_bytes:
        return False
    url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            files = {"photo": ("chart.png", image_bytes, "image/png")}
            data = {"chat_id": settings.TELEGRAM_CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"}
            if reply_markup:
                import json
                data["reply_markup"] = json.dumps(reply_markup)
            r = await client.post(url, data=data, files=files)
            return r.status_code == 200
    except Exception as e:
        print(f"Telegram photo error: {e}")
        return False

async def send_telegram(message):
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
        print("Telegram not configured")
        return False
    url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"
    chunks = _split_message(message or "")
    if not chunks:
        return False

    all_ok = True
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            for i, chunk in enumerate(chunks):
                payload = {
                    "chat_id": settings.TELEGRAM_CHAT_ID,
                    "text": chunk,
                    "parse_mode": "HTML",
                }
                r = await client.post(url, json=payload)
                if r.status_code != 200:
                    # retry without parse_mode if HTML fails
                    print(f"Telegram error: {r.status_code} - {r.text[:120]}")
                    payload.pop("parse_mode", None)
                    r2 = await client.post(url, json=payload)
                    if r2.status_code != 200:
                        print(f"Telegram retry error: {r2.status_code} - {r2.text[:120]}")
                        all_ok = False
                if i < len(chunks) - 1:
                    # small gap between parts
                    import asyncio
                    await asyncio.sleep(0.35)
        return all_ok
    except Exception as e:
        print(f"Telegram error: {e}")
        return False


async def build_max_outcome_section(compact=True):
    """
    Report outcome Max Strategy (ARMED / TRIGGERED / performance).
    Usa shadow + plans + signals già in Mongo. Non ricalcola la strategia.
    """
    db = get_db()

    shadow = await db.agent_state.find_one({"_id": "max_strategy_shadow"}) or {}
    action_counts = shadow.get("action_counts") or {}
    status_counts = shadow.get("status_counts") or {}
    regime = shadow.get("regime") or "—"
    version = shadow.get("strategy_version") or "max"
    live = bool(shadow.get("live_execution_enabled"))

    # Piani lifecycle
    state_rows = await db.max_strategy_plans.aggregate([
        {"$group": {"_id": "$lifecycle_state", "count": {"$sum": 1}}},
    ]).to_list(30)
    plan_states = {row["_id"] or "UNKNOWN": row["count"] for row in state_rows}

    total_plans = await db.max_strategy_plans.count_documents({})
    active_plans = await db.max_strategy_plans.count_documents({"is_active": True})
    triggered_plans = await db.max_strategy_plans.count_documents({"triggered_at": {"$ne": None}})

    # Outcome su piani triggered (se presenti)
    triggered_docs = await db.max_strategy_plans.find(
        {"triggered_at": {"$ne": None}},
        {"outcomes": 1, "ticker": 1, "lifecycle_state": 1},
    ).to_list(500)

    def _avg(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return round(sum(values) / len(values), 2) if values else None

    mfe = [(p.get("outcomes") or {}).get("mfe_pct") for p in triggered_docs]
    mae = [(p.get("outcomes") or {}).get("mae_pct") for p in triggered_docs]
    r5 = [(p.get("outcomes") or {}).get("return_5d_pct") for p in triggered_docs]
    r10 = [(p.get("outcomes") or {}).get("return_10d_pct") for p in triggered_docs]

    avg_mfe = _avg(mfe)
    avg_mae = _avg(mae)
    avg_r5 = _avg(r5)
    avg_r10 = _avg(r10)
    win5 = [v for v in r5 if isinstance(v, (int, float))]
    win_rate_5d = round(sum(1 for v in win5 if v > 0) / len(win5) * 100, 1) if win5 else None

    # Top ARMED dal shadow (se disponibili)
    candidates = shadow.get("candidates") or []
    armed = [
        c for c in candidates
        if c.get("shadow_action") == "WOULD_ARM" or c.get("plan_status") in ("ARMED", "TRIGGERED")
    ][:5]

    memory = await db.agent_memory_alpha_strategist.find_one({"_id": "params"}) or {}
    live = bool(memory.get("max_live_enabled", live))

    now_labels = {
        "ARMED": "in attesa del trigger",
        "TRIGGERED": "con il trigger toccato",
        "CONFIRMED_4H": "confermati",
        "CONFIRMED_DAILY": "confermati sul daily",
        "WAIT_RETEST": "in attesa del retest",
    }
    done_labels = {
        "SUPERSEDED": "sostituiti da un piano nuovo",
        "CLOSED": "chiusi",
        "INVALIDATED": "rotti prima dell'ingresso",
        "EXPIRED": "scaduti",
    }

    lines = ["<b>Max</b>"]
    lines.append(
        f"Regime {regime}. "
        + ("Compra davvero." if live else "Solo osserva: non manda ordini.")
    )
    lines.append(
        "Oggi sui titoli guardati: "
        f"{action_counts.get('WOULD_ARM', 0)} pronti da armare, "
        f"{action_counts.get('WOULD_BUY', 0)} da comprare subito, "
        f"{action_counts.get('WOULD_WAIT', 0)} in attesa, "
        f"{action_counts.get('WOULD_REJECT', 0)} scartati."
    )
    open_bits = [f"{plan_states.get(key, 0)} {label}" for key, label in now_labels.items() if plan_states.get(key)]
    done_bits = [f"{plan_states.get(key, 0)} {label}" for key, label in done_labels.items() if plan_states.get(key)]
    if open_bits:
        lines.append("Piani aperti: " + ", ".join(open_bits) + ".")
    if done_bits:
        lines.append("Piani già finiti: " + ", ".join(done_bits) + ".")
    if avg_mfe is not None or avg_r5 is not None:
        bits = []
        if avg_mfe is not None:
            bits.append(f"il miglior allungo medio è {avg_mfe:+.1f}%")
        if avg_mae is not None:
            bits.append(f"la peggior escursione {avg_mae:+.1f}%")
        if avg_r5 is not None:
            wr = f", {win_rate_5d:.0f} su 100 in guadagno" if win_rate_5d is not None else ""
            bits.append(f"a 5 giorni {avg_r5:+.1f}%{wr}")
        lines.append("Sui piani che sono partiti, " + ", ".join(bits) + ".")

    if armed and not compact:
        lines.append("")
        lines.append("<b>Top ARMED ora</b>")
        for c in armed:
            t = c.get("ticker", "?")
            score = c.get("max_score")
            score_s = f" score {score}" if score is not None else ""
            lines.append(f"  • {t}{score_s} · {c.get('plan_status', c.get('shadow_action', ''))}")

    return "\n".join(lines)


async def send_max_outcome_report():
    """Report Max standalone (manuale o cron)."""
    try:
        body = await build_max_outcome_section(compact=False)
        msg = f"<b>📊 Max Outcome Report</b>\n\n{body}\n\n<i>{datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC</i>"
        ok = await send_telegram(msg)
        print("📱 Max outcome report sent" if ok else "📱 Max outcome report failed")
        return ok
    except Exception as e:
        print(f"Max outcome report error: {e}")
        try:
            await send_telegram(f"⚠️ Max outcome report error: {e}")
        except Exception:
            pass
        return False


async def send_daily_briefing():
    """Morning briefing con stato mercato, top picks, portfolio + Max snapshot."""
    db = get_db()
    sectors = await db.sectors.find().sort("composite_score", -1).to_list(20)
    assets = await db.assets.find(
        {}, {"ticker": 1, "setup_score": 1, "setup_type": 1, "rsi": 1, "price": 1, "sector_code": 1}
    ).to_list(300)
    market_ctx = await db.market_context.find_one({"_id": "latest"})
    alpaca_state = await db.auto_trader.find_one({"_id": "alpaca_state"})

    if not assets:
        await send_telegram("SwingLab: No data available.")
        return

    regime = market_ctx.get("market_regime", "UNKNOWN") if market_ctx else "UNKNOWN"
    confidence = market_ctx.get("regime_confidence", 0) if market_ctx else 0

    sorted_assets = sorted(assets, key=lambda x: x.get("setup_score", 0), reverse=True)
    strong_buys = [a for a in sorted_assets if a.get("setup_score", 0) >= 65]
    buys = [a for a in sorted_assets if 50 <= a.get("setup_score", 0) < 65]
    oversold = [a for a in assets if a.get("rsi", 50) <= 30]
    overbought = [a for a in assets if a.get("rsi", 50) >= 70]

    equity = alpaca_state.get("equity", 0) if alpaca_state else 0
    positions = alpaca_state.get("positions", 0) if alpaca_state else 0

    regime_emoji = {"BULL": "🟢", "NEUTRAL": "🟡", "BEAR": "🟠", "CRASH": "🔴"}.get(regime, "⚪")

    msg = "<b>🌅 SwingLab Morning Briefing</b>\n\n"
    msg += f"<b>Market:</b> {regime_emoji} {regime} ({confidence:.0f}%)\n"
    if sectors:
        top = sectors[0]
        msg += f"<b>Top Sector:</b> {top.get('code', '')} ({top.get('name', '')}) Score: {top.get('composite_score', 0):.1f}\n"
    msg += f"\n<b>Portfolio:</b> ${equity:,.0f} | {positions} positions\n"
    msg += f"\n<b>Signals:</b>\n"
    msg += f"  🔥 Strong Buy: {len(strong_buys)}\n"
    msg += f"  📈 Buy: {len(buys)}\n"
    msg += f"  📉 Oversold: {len(oversold)}\n"
    msg += f"  ⚠️ Overbought: {len(overbought)}\n"

    if strong_buys:
        msg += f"\n<b>🔥 TOP PICKS:</b>\n"
        for a in strong_buys[:5]:
            t = a.get("ticker", "")
            msg += f"  <b>{t}</b> ({get_stock_name(t)}) ${a.get('price', 0):.2f} Score:{a.get('setup_score', 0)} [{a.get('setup_type', '')}]\n"

    # Max snapshot (compatto) — non interrompe il briefing se fallisce
    try:
        max_section = await build_max_outcome_section(compact=True)
        msg += f"\n{max_section}\n"
    except Exception as e:
        print(f"Morning Max section skipped: {e}")

    await send_telegram(msg)
    print("📱 Daily briefing sent")


async def send_evening_report():
    """Evening report con P&L del giorno + Max outcome."""
    db = get_db()
    today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

    trades = await db.trade_history.find({"date": {"$gte": today}}).to_list(50)
    buys_today = [t for t in trades if t.get("side") == "buy"]
    sells_today = [t for t in trades if t.get("side") == "sell"]

    alpaca_state = await db.auto_trader.find_one({"_id": "alpaca_state"})
    equity = alpaca_state.get("equity", 0) if alpaca_state else 0

    msg = "<b>Report della sera</b>\n\n"
    msg += f"Capitale ${equity:,.2f}\n"
    msg += f"Oggi: {len(buys_today)} acquisti, {len(sells_today)} vendite\n"

    if sells_today:
        total_pnl = sum(t.get("pnl_pct", 0) for t in sells_today)
        wins = sum(1 for t in sells_today if t.get("pnl_pct", 0) > 0)
        msg += f"\n<b>Chiusi oggi</b>\n"
        for t in sells_today:
            emoji = "🟢" if t.get("pnl_pct", 0) > 0 else "🔴"
            ticker = t.get("ticker", "")
            msg += f"  {emoji} {ticker} ({get_stock_name(ticker)}) {t.get('pnl_pct', 0):+.1f}% [{t.get('reason', '')}]\n"
        msg += f"\n<b>Day P&L:</b> {total_pnl:+.1f}% | {wins}/{len(sells_today)} wins\n"

    if buys_today:
        msg += f"\n<b>Comprati oggi</b>\n"
        for t in buys_today:
            ticker = t.get("ticker", "")
            msg += f"  🟡 {ticker} ({get_stock_name(ticker)}) {t.get('shares', 0)} shares @ ${t.get('entry_price', 0):.2f}\n"

    try:
        from app.routes.agents import apm_position_targets
        book = await apm_position_targets()
        rows = book.get("positions") or []
        if rows:
            msg += "\n<b>Posizioni aperte</b>\n"
            for row in rows:
                ticker = row.get("ticker")
                strategy = row.get("strategy") or "—"
                if ticker == "SPY":
                    msg += f"{ticker} · {strategy} · senza stop\n"
                    continue
                bits = []
                for index, key in enumerate(("t1", "t2", "t3"), start=1):
                    slot = (row.get("targets") or {}).get(key) or {}
                    if not slot.get("price"):
                        continue
                    bits.append(f"T{index} {slot['price']} {'PRESO' if slot.get('taken') else 'APERTO'}")
                stop = row.get("stop_loss") or 0
                msg += f"{ticker} · {strategy} · {float(row.get('pnl_pct') or 0):+.1f}%\n"
                msg += f"Stop {stop or '—'}"
                if bits:
                    msg += " · " + " · ".join(bits)
                msg += "\n"
    except Exception as e:
        print(f"Evening positions skipped: {e}")

    # Max outcome insieme agli altri report
    try:
        max_section = await build_max_outcome_section(compact=True)
        msg += f"\n{max_section}\n"
    except Exception as e:
        print(f"Evening Max section skipped: {e}")
        msg += f"\n⚠️ Max section error: {e}\n"

    await send_telegram(msg)
    print("📱 Evening report sent")
