"""
SwingLab Telegram Routes
Endpoint per test connessione + trigger manuale briefing/report/Max.
"""

from fastapi import APIRouter
from datetime import datetime
from app.config import settings as app_settings
from app.services.telegram_bot import (
    send_telegram,
    send_daily_briefing,
    send_evening_report,
    send_max_outcome_report,
)

router = APIRouter()


@router.post("/test")
async def telegram_test():
    """Test connessione Telegram bot."""
    if not app_settings.TELEGRAM_BOT_TOKEN:
        return {
            "success": False,
            "error": "TELEGRAM_BOT_TOKEN not configured",
            "hint": "Add TELEGRAM_BOT_TOKEN to Render env vars",
        }
    if not app_settings.TELEGRAM_CHAT_ID:
        return {
            "success": False,
            "error": "TELEGRAM_CHAT_ID not configured",
            "hint": "Add TELEGRAM_CHAT_ID to Render env vars",
        }

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    msg = (
        "🧪 <b>SwingLab Test Message</b>\n\n"
        f"✅ Connection OK!\n"
        f"⏰ Time: {now}\n"
        f"🤖 Bot is working!\n\n"
        "You will receive notifications for:\n"
        "  • 🟢 Buy/Sell executed\n"
        "  • 🚨 Software SL/TP triggered\n"
        "  • 📈 Trailing stops\n"
        "  • 🌅 Daily briefings (+ Max snapshot)\n"
        "  • 🌙 Evening reports (+ Max outcome)\n"
        "  • 📐 Max outcome report"
    )

    result = await send_telegram(msg)

    if result:
        return {
            "success": True,
            "message": "Test message sent successfully!",
            "chat_id": app_settings.TELEGRAM_CHAT_ID,
            "sent_at": now,
        }
    return {
        "success": False,
        "error": "Failed to send message",
        "hints": [
            "Check TELEGRAM_BOT_TOKEN is correct",
            "Check TELEGRAM_CHAT_ID is correct",
            "Make sure you pressed START on the bot",
            "Check Render logs for details",
        ],
    }


@router.post("/briefing")
async def telegram_briefing():
    """Morning Briefing (include snapshot Max)."""
    try:
        await send_daily_briefing()
        return {
            "success": True,
            "message": "Morning briefing sent!",
            "sent_at": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@router.post("/report")
async def telegram_report():
    """Evening Report (include Max outcome)."""
    try:
        await send_evening_report()
        return {
            "success": True,
            "message": "Evening report sent!",
            "sent_at": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@router.post("/max-report")
async def telegram_max_report():
    """Report standalone Max Strategy (ARMED/TRIGGERED/outcome)."""
    try:
        ok = await send_max_outcome_report()
        return {
            "success": bool(ok),
            "message": "Max outcome report sent!" if ok else "Send failed (check Telegram config/logs)",
            "sent_at": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@router.get("/status")
async def telegram_status():
    return {
        "configured": bool(app_settings.TELEGRAM_BOT_TOKEN and app_settings.TELEGRAM_CHAT_ID),
        "has_token": bool(app_settings.TELEGRAM_BOT_TOKEN),
        "has_chat_id": bool(app_settings.TELEGRAM_CHAT_ID),
        "token_preview": (
            app_settings.TELEGRAM_BOT_TOKEN[:10] + "..." + app_settings.TELEGRAM_BOT_TOKEN[-4:]
            if app_settings.TELEGRAM_BOT_TOKEN else None
        ),
        "chat_id": app_settings.TELEGRAM_CHAT_ID if app_settings.TELEGRAM_CHAT_ID else None,
    }

@router.post("/webhook")
async def telegram_webhook(payload: dict):
    """Handle inline button callbacks."""
    cb = (payload.get("callback_query") or {})
    data = cb.get("data") or ""
    if not data:
        return {"ok": True}
    parts = data.split(":")
    action = parts[0] if parts else ""
    ticker = parts[1] if len(parts) > 1 else ""
    if action == "buy_now" and ticker:
        from app.services.alpaca_trader import place_notional_buy
        from app.services.telegram_bot import send_telegram
        order = await place_notional_buy(ticker, 2000)
        await send_telegram(f"BUY now {ticker}: {'ok' if order else 'failed'}")
    elif action == "wait" and ticker:
        from app.services.telegram_bot import send_telegram
        await send_telegram(f"Ok, aspetto trigger su {ticker}")
    return {"ok": True}


@router.api_route("/test-chart", methods=["GET", "POST"])
async def telegram_test_chart():
    """Send a sample strategy chart to Telegram."""
    from app.services.chart_print import render_chart, build_caption
    from app.services.telegram_bot import send_telegram_photo
    from app.db.mongodb import get_db
    db = get_db()
    doc = await db.stock_bars.find_one({"ticker": "BSX"}, {"bars": 1})
    bars = (doc or {}).get("bars") or []
    if not bars:
        # synthetic for test
        import random
        base = 44.0
        bars = []
        for i in range(40):
            o = base + random.uniform(-1, 1)
            c = o + random.uniform(-0.5, 0.5)
            h = max(o, c) + random.uniform(0, 0.3)
            l = min(o, c) - random.uniform(0, 0.3)
            bars.append({"open": o, "high": h, "low": l, "close": c, "volume": random.randint(1000, 5000)})
            base = c
    levels = {"entry": 44.0, "stop": 41.5, "t1": 47.5, "t2": 50.0, "poc": 45.2}
    img = render_chart("BSX", bars, levels)
    if not img:
        return {"success": False, "error": "render failed"}
    markup = {"inline_keyboard": [[
        {"text": "Compra ora", "callback_data": "buy_now:BSX"},
        {"text": "Aspetta trigger", "callback_data": "wait:BSX"},
    ]]}
    ok = await send_telegram_photo(img, build_caption("BSX", levels, "GOOD", "ARMED"), markup)
    return {"success": ok}

