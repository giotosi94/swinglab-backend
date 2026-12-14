import httpx
import asyncio
from app.config import settings
from app.db.mongodb import get_db
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


ALPACA_BASE = "https://paper-api.alpaca.markets" if settings.ALPACA_PAPER else "https://api.alpaca.markets"
ALPACA_DATA = "https://data.alpaca.markets"


LAST_ALPACA_ERROR = None

HEADERS = {
    "APCA-API-KEY-ID": settings.ALPACA_API_KEY,
    "APCA-API-SECRET-KEY": settings.ALPACA_SECRET_KEY,
}


async def alpaca_request(method, url, json=None):
    async with httpx.AsyncClient(timeout=30) as client:
        if method == "GET":
            r = await client.get(url, headers=HEADERS)
        elif method == "POST":
            r = await client.post(url, headers=HEADERS, json=json)
        elif method == "DELETE":
            r = await client.delete(url, headers=HEADERS)
        else:
            return None
        if r.status_code in (200, 201, 204):
            return r.json() if r.text else {}
        else:
            err = "Alpaca error {}: {}".format(r.status_code, r.text[:300])
            print(err)
            global LAST_ALPACA_ERROR
            LAST_ALPACA_ERROR = {"status": r.status_code, "text": r.text[:300]}
            return None


# ============================================
# ACCOUNT & POSITIONS
# ============================================

async def get_account():
    return await alpaca_request("GET", "{}/v2/account".format(ALPACA_BASE))


async def get_positions():
    return await alpaca_request("GET", "{}/v2/positions".format(ALPACA_BASE))


async def get_orders(status="all", limit=50, nested=True):
    url = "{}/v2/orders?status={}&limit={}&direction=desc&nested={}".format(
        ALPACA_BASE, status, limit, str(nested).lower()
    )
    return await alpaca_request("GET", url)


# ============================================
# 🆕 ASSET INFO (per check fractionable)
# ============================================

async def get_asset_info(symbol: str):
    """
    🆕 Ritorna info su un asset Alpaca, incluso il flag fractionable.
    Usato dal RiskManager per filtrare titoli non frazionabili.
    """
    return await alpaca_request("GET", "{}/v2/assets/{}".format(ALPACA_BASE, symbol))


async def is_fractionable(symbol: str) -> bool:
    """🆕 Check rapido se un titolo supporta fractional shares."""
    info = await get_asset_info(symbol)
    if info:
        return bool(info.get("fractionable", False))
    return False


# ============================================
# ORDERS — Place (modificato per supportare qty float)
# ============================================

async def place_order(symbol, qty, side, order_type="market", time_in_force="day", limit_price=None, stop_price=None):
    """
    🔧 Modificato: qty può essere float (per fractional).
    """
    order = {
        "symbol": symbol,
        "qty": str(qty),  # Alpaca accetta stringhe sia per int che per float
        "side": side,
        "type": order_type,
        "time_in_force": time_in_force,
    }
    if limit_price:
        order["limit_price"] = str(limit_price)
    if stop_price:
        order["stop_price"] = str(stop_price)
    result = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=order)
    if result:
        db = get_db()
        await db.alpaca_orders.insert_one({
            "order_id": result.get("id"),
            "symbol": symbol,
            "qty": float(qty),  # 🔧 salvato come float
            "side": side,
            "type": order_type,
            "status": result.get("status"),
            "created_at": datetime.utcnow(),
            "raw": result,
        })
    return result


# ============================================
# 🆕 NOTIONAL BUY (acquisto in dollari, supporta fractional)
# ============================================

async def place_notional_buy(symbol: str, notional_usd: float, time_in_force: str = "day"):
    """
    🆕 Piazza un BUY market notional (in dollari) — supporta fractional shares.
    
    Esempio: place_notional_buy("LIN", 2000) compra $2.000 di LIN
    (potrebbe risultare in 3.809 shares se LIN vale $525).
    
    NOTA: Alpaca permette notional SOLO con:
    - type=market
    - time_in_force=day
    - NO order_class (no bracket diretto)
    """
    order = {
        "symbol": symbol,
        "notional": str(round(notional_usd, 2)),
        "side": "buy",
        "type": "market",
        "time_in_force": time_in_force,
    }
    
    result = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=order)
    
    if result:
        db = get_db()
        await db.alpaca_orders.insert_one({
            "order_id": result.get("id"),
            "symbol": symbol,
            "notional": float(notional_usd),
            "side": "buy",
            "type": "market_notional",
            "status": result.get("status"),
            "created_at": datetime.utcnow(),
            "raw": result,
        })
        print(f"  💵 NOTIONAL BUY {symbol}: ${notional_usd:.2f} (id={result.get('id', '')[:8]})")
    else:
        print(f"  ❌ NOTIONAL BUY {symbol} FAILED: ${notional_usd:.2f}")
    
    return result


# ============================================
# 🆕 WAIT FOR FILL (polling)
# ============================================

async def wait_for_fill(order_id: str, timeout_sec: int = 15, poll_interval: float = 1.0):
    """
    🆕 Polla un ordine fino a fill (o timeout).
    
    Ritorna dict con:
    - filled: bool
    - filled_qty: float (quantità effettivamente acquistata, frazionaria)
    - filled_avg_price: float (prezzo medio di esecuzione)
    - status: str
    - order: dict completo
    
    Necessario dopo place_notional_buy per ottenere la qty reale
    e poi piazzare SL/TP con quella quantità.
    """
    url = "{}/v2/orders/{}".format(ALPACA_BASE, order_id)
    elapsed = 0
    
    while elapsed < timeout_sec:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(url, headers=HEADERS)
                if r.status_code == 200:
                    order = r.json()
                    status = order.get("status", "")
                    filled_qty = float(order.get("filled_qty", 0) or 0)
                    
                    if status == "filled" and filled_qty > 0:
                        return {
                            "filled": True,
                            "filled_qty": filled_qty,
                            "filled_avg_price": float(order.get("filled_avg_price", 0) or 0),
                            "status": status,
                            "order": order,
                        }
                    elif status in ("canceled", "rejected", "expired"):
                        return {
                            "filled": False,
                            "filled_qty": 0,
                            "filled_avg_price": 0,
                            "status": status,
                            "order": order,
                        }
        except Exception as e:
            print(f"  ⚠️  wait_for_fill poll error: {e}")
        
        await asyncio.sleep(poll_interval)
        elapsed += poll_interval
    
    # Timeout — leggi ultimo stato
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(url, headers=HEADERS)
            if r.status_code == 200:
                order = r.json()
                filled_qty = float(order.get("filled_qty", 0) or 0)
                return {
                    "filled": filled_qty > 0,
                    "filled_qty": filled_qty,
                    "filled_avg_price": float(order.get("filled_avg_price", 0) or 0),
                    "status": order.get("status", "timeout"),
                    "order": order,
                }
    except Exception:
        pass
    
    return {"filled": False, "filled_qty": 0, "filled_avg_price": 0, "status": "timeout", "order": None}


# ============================================
# 🆕 PLACE BRACKETS AFTER FILL (SL + TP separati, qty frazionaria)
# ============================================



async def place_notional_short(symbol: str, notional_usd: float, time_in_force: str = "day"):
    """Piazza un SHORT market notional (sell). Richiede conto margin e titolo shortable."""
    order = {
        "symbol": symbol,
        "notional": str(round(notional_usd, 2)),
        "side": "sell",
        "type": "market",
        "time_in_force": time_in_force,
    }
    result = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=order)
    if result:
        db = get_db()
        await db.alpaca_orders.insert_one({
            "order_id": result.get("id"),
            "symbol": symbol,
            "notional": float(notional_usd),
            "side": "sell",
            "type": "market",
            "status": result.get("status"),
            "created_at": datetime.utcnow(),
            "raw": result,
            "intent": "short",
        })
    return result


async def place_short_brackets_after_fill(symbol: str, qty: float, take_profit: float, stop_loss: float, time_in_force: str = "gtc"):
    """Brackets for a short: buy stop above (cover), buy limit below (target)."""
    result = {"stop_loss_order": None, "take_profit_order": None, "errors": []}
    qty_str = str(round(abs(qty), 4))
    # Stop loss = buy stop above entry
    try:
        sl_payload = {
            "symbol": symbol,
            "qty": qty_str,
            "side": "buy",
            "type": "stop",
            "time_in_force": time_in_force,
            "stop_price": str(round(stop_loss, 2)),
        }
        result["stop_loss_order"] = await _post_order(sl_payload)
    except Exception as e:
        result["errors"].append(f"sl: {e}")
    # Take profit = buy limit below entry
    try:
        tp_payload = {
            "symbol": symbol,
            "qty": qty_str,
            "side": "buy",
            "type": "limit",
            "time_in_force": time_in_force,
            "limit_price": str(round(take_profit, 2)),
        }
        result["take_profit_order"] = await _post_order(tp_payload)
    except Exception as e:
        result["errors"].append(f"tp: {e}")
    return result

async def place_brackets_after_fill(symbol: str, qty: float, take_profit: float, stop_loss: float,
                                     time_in_force: str = "gtc"):
    """
    🆕 Dopo un buy notional con fill, piazza SL e TP separati con qty frazionaria.
    
    Alpaca NON permette bracket+notional, quindi facciamo:
    1. STOP LOSS sell order (type=stop)
    2. TAKE PROFIT sell order (type=limit)
    
    NOTA: non sono linkati come OCO (Alpaca non supporta OCO con fractional).
    L'Executor / RiskManager si occupa di cancellare l'altro quando uno triggera.
    
    Ritorna dict con i 2 ordini piazzati.
    """
    result = {"stop_loss_order": None, "take_profit_order": None, "errors": []}
    
    qty_str = str(round(abs(qty), 4))

    try:
        sl_payload = {
            "symbol": symbol,
            "qty": qty_str,
            "side": "sell",
            "type": "stop",
            "time_in_force": "day",
            "stop_price": str(round(stop_loss, 2)),
        }
        sl_result = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=sl_payload)
        if sl_result:
            result["stop_loss_order"] = sl_result
            print(f"    SL fractional day {symbol}: qty={qty_str} @ ${stop_loss:.2f}")
        else:
            result["errors"].append("SL order failed")
    except Exception as e:
        result["errors"].append(f"SL: {str(e)}")
        print(f"    SL error {symbol}: {e}")

    # T1/T2/T3 restano nell'APM (30/30/25). Un limit sulla stessa qty blocca lo stop.
    result["take_profit_order"] = None
    return result


async def sync_fractional_stops():
    """Day stop on the full fractional qty. Keeps the existing stop price. Does not touch a stop that already matches."""
    import asyncio
    from app.services.structure_targets import scale_levels

    positions = await get_positions() or []
    orders = await get_orders(status="open", limit=200) or []
    db = get_db()
    by_symbol = {}
    for order in orders:
        by_symbol.setdefault(order.get("symbol"), []).append(order)

    placed = []
    for pos in positions:
        symbol = pos.get("symbol")
        raw_qty = float(pos.get("qty") or 0)
        if not symbol or raw_qty <= 0:
            continue
        if symbol == "SPY":
            for order in by_symbol.get(symbol, []):
                if order.get("side") == "sell" and order.get("id"):
                    await alpaca_request("DELETE", "{}/v2/orders/{}".format(ALPACA_BASE, order["id"]))
            placed.append({"symbol": "SPY", "ok": True, "mode": "unmanaged"})
            continue
        entry = float(pos.get("avg_entry_price") or 0)
        current = float(pos.get("current_price") or 0)
        qty = int(abs(raw_qty) * 10000) / 10000
        buy = await db.trade_history.find_one(
            {"ticker": symbol, "side": "buy", "sell_linked": {"$ne": True}},
            sort=[("date", -1)],
        )
        trailing = await db.trailing_stops.find_one({"ticker": symbol})
        db_stop = float((buy or {}).get("stop_loss") or 0)
        trail = float((trailing or {}).get("stop_price") or 0)
        open_orders = by_symbol.get(symbol, [])
        live_stops = [o for o in open_orders if o.get("type") in ("stop", "stop_limit")]
        live_stop = float(live_stops[0].get("stop_price") or 0) if live_stops else 0
        stop_price = db_stop or trail or live_stop
        source = "db" if db_stop else ("trail" if trail else ("live" if live_stop else "default"))
        if stop_price <= 0 and entry > 0:
            stop_price = round(entry * 0.94, 2)
            source = "default"
        if stop_price <= 0:
            placed.append({"symbol": symbol, "ok": False, "error": "no stop price"})
            continue
        stop_price = round(stop_price, 2)

        matching = False
        for order in live_stops:
            try:
                same_qty = abs(float(order.get("qty") or 0) - qty) < 0.001
                same_px = abs(float(order.get("stop_price") or 0) - stop_price) < 0.02
            except (TypeError, ValueError):
                same_qty = same_px = False
            if same_qty and same_px and order.get("time_in_force") == "day":
                matching = True
                break
        levels = scale_levels(entry, (buy or {}).get("target") or 0, buy, current)
        if not matching:
            remembered = None
            if live_stops:
                remembered = {
                    "qty": live_stops[0].get("qty"),
                    "stop_price": live_stops[0].get("stop_price"),
                    "time_in_force": live_stops[0].get("time_in_force") or "day",
                }
            for order in open_orders:
                if order.get("id"):
                    await alpaca_request("DELETE", "{}/v2/orders/{}".format(ALPACA_BASE, order["id"]))
            await asyncio.sleep(0.6)
            global LAST_ALPACA_ERROR
            LAST_ALPACA_ERROR = None
            created = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json={
                "symbol": symbol,
                "qty": str(qty),
                "side": "sell",
                "type": "stop",
                "time_in_force": "day",
                "stop_price": str(stop_price),
            })
            if not created and remembered and remembered.get("qty") and remembered.get("stop_price"):
                await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json={
                    "symbol": symbol,
                    "qty": str(remembered["qty"]),
                    "side": "sell",
                    "type": "stop",
                    "time_in_force": remembered["time_in_force"],
                    "stop_price": str(remembered["stop_price"]),
                })
                placed.append({"symbol": symbol, "ok": False, "error": LAST_ALPACA_ERROR, "restored": True})
                continue
            if not created:
                placed.append({"symbol": symbol, "ok": False, "error": LAST_ALPACA_ERROR})
                continue

        t3 = (levels.get("t3") or {}).get("price") or 0
        if buy:
            updates = {}
            if not db_stop:
                updates["stop_loss"] = stop_price
            if not buy.get("target") and t3:
                updates["target"] = t3
            if not buy.get("adaptive_t1_pct") and levels.get("t1"):
                updates["adaptive_t1_pct"] = levels["t1"]["pct"]
                updates["adaptive_t2_pct"] = levels["t2"]["pct"]
                updates["adaptive_t3_pct"] = levels["t3"]["pct"]
            if updates:
                await db.trade_history.update_one({"_id": buy["_id"]}, {"$set": updates})
        else:
            alert = await db.telegram_alerts.find_one({"ticker": symbol})
            channel = "MAX" if alert else ""
            await db.trade_history.insert_one({
                "ticker": symbol,
                "side": "buy",
                "entry_price": entry,
                "shares": qty,
                "stop_loss": stop_price,
                "target": t3,
                "adaptive_t1_pct": (levels.get("t1") or {}).get("pct"),
                "adaptive_t2_pct": (levels.get("t2") or {}).get("pct"),
                "adaptive_t3_pct": (levels.get("t3") or {}).get("pct"),
                "setup_type": "max_confirmed" if channel == "MAX" else "adopted",
                "channel": channel,
                "confluence": 0,
                "sell_linked": False,
                "date": datetime.utcnow(),
                "source": "fractional_stop_repair",
            })
        placed.append({
            "symbol": symbol,
            "ok": True,
            "qty": qty,
            "stop": stop_price,
            "source": source,
            "replaced": not matching,
            "t1": (levels.get("t1") or {}).get("price"),
            "t2": (levels.get("t2") or {}).get("price"),
            "t3": t3,
        })
    return {"placed": placed, "count": len(placed)}


async def place_long_oco(symbol: str, qty: float, take_profit: float, stop_loss: float):
    """One OCO sell for the whole-share part. Alpaca rejects two separate sells on the same qty."""
    whole = int(abs(qty))
    if whole < 1:
        return {"ok": False, "error": "qty < 1"}
    global LAST_ALPACA_ERROR
    LAST_ALPACA_ERROR = None
    payload = {
        "symbol": symbol,
        "qty": str(whole),
        "side": "sell",
        "type": "limit",
        "time_in_force": "gtc",
        "order_class": "oco",
        "take_profit": {"limit_price": str(round(take_profit, 2))},
        "stop_loss": {"stop_price": str(round(stop_loss, 2))},
    }
    result = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=payload)
    if not result:
        # Fallback: stop only, so the position is at least protected.
        LAST_ALPACA_ERROR = None
        stop_payload = {
            "symbol": symbol,
            "qty": str(whole),
            "side": "sell",
            "type": "stop",
            "time_in_force": "gtc",
            "stop_price": str(round(stop_loss, 2)),
        }
        stop_res = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=stop_payload)
        return {
            "ok": bool(stop_res),
            "mode": "stop_only",
            "order_id": (stop_res or {}).get("id"),
            "error": None if stop_res else LAST_ALPACA_ERROR,
        }
    return {"ok": True, "mode": "oco", "order_id": result.get("id"), "error": None}

async def place_oco_order(
    symbol: str,
    qty: int,
    take_profit_price: float,
    stop_loss_price: float,
    time_in_force: str = "gtc",
):
    """
    🎯 Piazza un ordine OCO (One-Cancels-Other) di vendita.
    LEGACY: usato solo per shares intere. Non compatibile con fractional.
    """
    payload = {
        "symbol": symbol,
        "qty": str(qty),
        "side": "sell",
        "type": "limit",
        "time_in_force": time_in_force,
        "limit_price": str(round(take_profit_price, 2)),
        "order_class": "oco",
        "stop_loss": {
            "stop_price": str(round(stop_loss_price, 2))
        },
        "take_profit": {
            "limit_price": str(round(take_profit_price, 2))
        }
    }
    result = await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=payload)
    if result:
        print(f"✅ OCO {symbol}: TP={take_profit_price:.2f} SL={stop_loss_price:.2f} id={result.get('id', '')[:8]}")
        db = get_db()
        await db.alpaca_orders.insert_one({
            "order_id": result.get("id"),
            "symbol": symbol,
            "qty": qty,
            "side": "sell",
            "type": "oco",
            "status": result.get("status"),
            "take_profit_price": round(take_profit_price, 2),
            "stop_loss_price": round(stop_loss_price, 2),
            "created_at": datetime.utcnow(),
            "raw": result,
        })
    else:
        print(f"❌ OCO {symbol} FAILED: TP={take_profit_price:.2f} SL={stop_loss_price:.2f}")
    return result


# ============================================
# Bracket Order (legacy — solo shares intere)
# ============================================

async def place_bracket_order(symbol, qty, limit_price, take_profit, stop_loss):
    """
    LEGACY: bracket order con shares intere.
    Mantenuto per retrocompat, ma il nuovo flusso usa place_notional_buy + place_brackets_after_fill.
    """
    order = {
        "symbol": symbol,
        "qty": str(qty),
        "side": "buy",
        "type": "limit",
        "time_in_force": "gtc",
        "limit_price": str(round(limit_price, 2)),
        "order_class": "bracket",
        "take_profit": {"limit_price": str(round(take_profit, 2))},
        "stop_loss": {"stop_price": str(round(stop_loss, 2))},
    }
    return await alpaca_request("POST", "{}/v2/orders".format(ALPACA_BASE), json=order)


# ============================================
# CANCEL / CLOSE
# ============================================

async def cancel_order(order_id):
    return await alpaca_request("DELETE", "{}/v2/orders/{}".format(ALPACA_BASE, order_id))


async def cancel_all_orders():
    return await alpaca_request("DELETE", "{}/v2/orders".format(ALPACA_BASE))


async def close_position(symbol):
    return await alpaca_request("DELETE", "{}/v2/positions/{}".format(ALPACA_BASE, symbol))



async def close_position_partial(symbol: str, qty: float):
    """
    🆕 v4.0 FASE 4 — Chiude parzialmente una posizione (X shares invece che tutta).
    
    Alpaca supporta partial close via query param `qty` sull'endpoint DELETE /positions/{symbol}.
    Supporta anche fractional shares.
    
    Esempio: close_position_partial("NOW", 60.5) chiude 60.5 shares di NOW.
    
    Ritorna:
    - dict con l'ordine sell creato (se successo)
    - None se errore
    """
    if qty <= 0:
        print(f"  ⚠️ close_position_partial: qty {qty} invalid for {symbol}")
        return None
    
    qty_str = str(round(qty, 4))  # max 4 decimali per fractional
    url = "{}/v2/positions/{}?qty={}".format(ALPACA_BASE, symbol, qty_str)
    
    result = await alpaca_request("DELETE", url)
    
    if result:
        db = get_db()
        await db.alpaca_orders.insert_one({
            "order_id": result.get("id"),
            "symbol": symbol,
            "qty": float(qty),
            "side": "sell",
            "type": "partial_close",
            "status": result.get("status"),
            "created_at": datetime.utcnow(),
            "raw": result,
            "source": "apm_scale_out",
        })
        print(f"  🟡 PARTIAL CLOSE {symbol}: {qty_str} shares (id={result.get('id', '')[:8]})")
    else:
        print(f"  ❌ PARTIAL CLOSE FAILED {symbol}: qty={qty_str}")
    
    return result


async def close_all_positions():
    return await alpaca_request("DELETE", "{}/v2/positions".format(ALPACA_BASE))


# ============================================
# UPDATE STOP LOSS (modificato per qty float)
# ============================================

async def update_stop_loss(symbol, new_stop_price):
    """
    Update stop loss by cancelling old SL and placing new one.
    Qty can be fractional. Stop price is snapped to a penny.
    """
    try:
        new_stop_price = round(float(new_stop_price) + 1e-8, 2)
        orders = await get_orders(status="open", limit=100)
        if not orders:
            return None
        for order in orders:
            if (order.get("symbol") == symbol and
                order.get("side") == "sell" and
                order.get("type") == "stop" and
                order.get("status") in ("new", "accepted", "pending_new")):
                old_stop = float(order.get("stop_price", 0))
                if new_stop_price > old_stop:
                    await cancel_order(order["id"])
                    # 🔧 qty preservato come stringa (può essere "3.809")
                    qty_raw = order.get("qty", "1")
                    new_order = await place_order(
                        symbol=symbol,
                        qty=qty_raw,
                        side="sell",
                        order_type="stop",
                        time_in_force="day",
                        stop_price=new_stop_price
                    )
                    if new_order:
                        print(f"  Updated SL {symbol}: ${old_stop} -> ${new_stop_price}")
                        return new_order
        return None
    except Exception as e:
        print(f"  Update SL error {symbol}: {e}")
        return None


async def get_latest_price(symbol):
    url = "{}/v2/stocks/{}/quotes/latest".format(ALPACA_DATA, symbol)
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(url, headers=HEADERS)
        if r.status_code == 200:
            data = r.json()
            quote = data.get("quote", {})
            return (quote.get("ap", 0) + quote.get("bp", 0)) / 2
    return None
    # ============================================
# PORTFOLIO HISTORY & SUMMARY
# ============================================

async def get_portfolio_history(period="1M", timeframe="1D"):
    url = "{}/v2/account/portfolio/history?period={}&timeframe={}".format(ALPACA_BASE, period, timeframe)
    return await alpaca_request("GET", url)


async def get_alpaca_summary():
    account = await get_account()
    positions = await get_positions()
    orders = await get_orders(status="all", limit=50)
    history = await get_portfolio_history()
    if not account:
        return {"error": "Cannot connect to Alpaca"}
    equity = float(account.get("equity", 0))
    cash = float(account.get("cash", 0))
    buying_power = float(account.get("buying_power", 0))
    portfolio_value = float(account.get("portfolio_value", 0))
    initial = float(account.get("last_equity", equity))
    pnl = equity - initial
    pnl_pct = (pnl / initial * 100) if initial > 0 else 0
    pos_list = []
    if positions:
        for p in positions:
            pos_list.append({
                "symbol": p.get("symbol"),
                "qty": float(p.get("qty", 0)),  # 🔧 ora float per fractional
                "side": p.get("side"),
                "entry_price": round(float(p.get("avg_entry_price", 0)), 2),
                "current_price": round(float(p.get("current_price", 0)), 2),
                "market_value": round(float(p.get("market_value", 0)), 2),
                "pnl": round(float(p.get("unrealized_pl", 0)), 2),
                "pnl_pct": round(float(p.get("unrealized_plpc", 0)) * 100, 2),
                "change_today": round(float(p.get("change_today", 0)) * 100, 2),
            })
    order_list = []
    if orders:
        for o in orders[:20]:
            order_data = {
                "id": o.get("id"),
                "symbol": o.get("symbol"),
                "qty": o.get("qty"),
                "notional": o.get("notional"),  # 🆕 mostra anche notional se presente
                "side": o.get("side"),
                "type": o.get("type"),
                "status": o.get("status"),
                "filled_avg_price": o.get("filled_avg_price"),
                "filled_qty": o.get("filled_qty"),  # 🆕 utile per debug fractional
                "created_at": o.get("created_at"),
                "limit_price": o.get("limit_price"),
                "stop_price": o.get("stop_price"),
                "order_class": o.get("order_class"),
            }
            # Include bracket legs
            if o.get("legs"):
                order_data["legs"] = []
                for leg in o["legs"]:
                    order_data["legs"].append({
                        "id": leg.get("id"),
                        "symbol": leg.get("symbol"),
                        "qty": leg.get("qty"),
                        "side": leg.get("side"),
                        "type": leg.get("type"),
                        "status": leg.get("status"),
                        "limit_price": leg.get("limit_price"),
                        "stop_price": leg.get("stop_price"),
                        "filled_avg_price": leg.get("filled_avg_price"),
                    })
            order_list.append(order_data)
    equity_history = []
    if history and history.get("equity"):
        timestamps = history.get("timestamp", [])
        equities = history.get("equity", [])
        pnls = history.get("profit_loss_pct", [])
        for i in range(len(timestamps)):
            if equities[i]:
                equity_history.append({
                    "date": datetime.fromtimestamp(timestamps[i]).strftime("%Y-%m-%d"),
                    "equity": round(equities[i], 2),
                    "pnl_pct": round((pnls[i] or 0) * 100, 2),
                })
    return {
        "connected": True,
        "paper": settings.ALPACA_PAPER,
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "buying_power": round(buying_power, 2),
        "portfolio_value": round(portfolio_value, 2),
        "daily_pnl": round(pnl, 2),
        "daily_pnl_pct": round(pnl_pct, 2),
        "positions": pos_list,
        "orders": order_list,
        "equity_history": equity_history,
        "account_status": account.get("status"),
    }


# ============================================
# LIVE PRICES
# ============================================
def _parse_alpaca_ts(value):
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        if "." in text:
            head, tail = text.split(".", 1)
            offset = ""
            for token in ("+", "-"):
                if token in tail:
                    index = tail.index(token)
                    offset = tail[index:]
                    tail = tail[:index]
                    break
            text = f"{head}.{tail[:6]}{offset}"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


def market_session_now():
    now = datetime.now(ZoneInfo("America/New_York"))
    if now.weekday() >= 5:
        session = "WEEKEND"
    else:
        minutes = now.hour * 60 + now.minute
        if 570 <= minutes < 960:
            session = "REGULAR"
        elif 240 <= minutes < 570:
            session = "PREMARKET"
        elif 960 <= minutes < 1200:
            session = "AFTERHOURS"
        else:
            session = "OVERNIGHT"
    return {
        "session": session,
        "is_regular": session == "REGULAR",
        "is_extended": session in ("PREMARKET", "AFTERHOURS"),
        "today_et": now.strftime("%Y-%m-%d"),
        "now_et": now.isoformat(),
    }


MACRO_SYMBOLS = {"SPY", "QQQ", "RSP", "IWM", "DIA"}

async def get_live_prices(symbols):
    if not symbols:
        return {}
    symbols_str = ",".join(symbols[:50])
    session = market_session_now()
    now_utc = datetime.now(timezone.utc)
    # Prefer SIP for macro indices, fall back to IEX
    has_macro = any(s in MACRO_SYMBOLS for s in symbols[:50])
    feeds = ("sip", "iex") if has_macro else ("iex",)
    async with httpx.AsyncClient(timeout=10) as client:
        data = {}
        for feed in feeds:
            url = "{}/v2/stocks/snapshots?symbols={}&feed={}".format(ALPACA_DATA, symbols_str, feed)
            try:
                r = await client.get(url, headers=HEADERS)
                if r.status_code == 200:
                    data = r.json()
                    if data:
                        break
            except Exception as e:
                print(f"Live prices {feed} error: {e}")
        if not data:
            return {}
        try:
            prices = {}
            for sym, snap in data.items():
                latest = snap.get("latestTrade", {})
                minute = snap.get("minuteBar", {})
                daily = snap.get("dailyBar", {})
                prev = snap.get("prevDailyBar", {})
                price = latest.get("p", 0) or minute.get("c", 0) or daily.get("c", 0)
                trade_dt = _parse_alpaca_ts(latest.get("t"))
                trade_date_et = None
                age_minutes = None
                if trade_dt:
                    trade_date_et = trade_dt.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
                    age_minutes = round((now_utc - trade_dt).total_seconds() / 60, 1)
                traded_today = trade_date_et == session["today_et"] if trade_date_et else False
                daily_dt = _parse_alpaca_ts(daily.get("t"))
                daily_date = daily_dt.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d") if daily_dt else None
                daily_is_today = daily_date == session["today_et"] if daily_date else False
                reference_close = (prev.get("c", 0) or price) if daily_is_today else (daily.get("c", 0) or prev.get("c", 0) or price)
                change = price - reference_close
                change_pct = (change / reference_close * 100) if reference_close > 0 else 0
                prices[sym] = {
                    "price": round(price, 2),
                    "prev_close": round(reference_close, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                    "volume": daily.get("v", 0),
                    "high": round(daily.get("h", 0), 2),
                    "low": round(daily.get("l", 0), 2),
                    "trade_time": trade_dt.isoformat() if trade_dt else None,
                    "trade_date_et": trade_date_et,
                    "traded_today": traded_today,
                    "stale": (not traded_today) or (session.get("is_open") and age_minutes is not None and age_minutes > 30),
                    "age_minutes": age_minutes,
                    "session": session["session"],
                }
            return prices
        except Exception as e:
            print("Live prices error: {}".format(e))
            return {}


async def get_crypto_prices(symbols=None):
    symbols = symbols or ["BTC/USD", "ETH/USD"]
    symbols_str = ",".join(symbols)
    url = "{}/v1beta3/crypto/us/snapshots?symbols={}".format(ALPACA_DATA, symbols_str)
    now_utc = datetime.now(timezone.utc)
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get(url, headers=HEADERS)
            if r.status_code != 200:
                return {}
            snapshots = r.json().get("snapshots", {})
            prices = {}
            for sym, snap in snapshots.items():
                latest = snap.get("latestTrade", {})
                minute = snap.get("minuteBar", {})
                daily = snap.get("dailyBar", {})
                prev = snap.get("prevDailyBar", {})
                price = latest.get("p", 0) or minute.get("c", 0) or daily.get("c", 0)
                prev_close = prev.get("c", 0) or price
                change = price - prev_close
                change_pct = (change / prev_close * 100) if prev_close > 0 else 0
                trade_dt = _parse_alpaca_ts(latest.get("t"))
                age_minutes = round((now_utc - trade_dt).total_seconds() / 60, 1) if trade_dt else None
                prices[sym] = {
                    "price": round(price, 2),
                    "prev_close": round(prev_close, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                    "volume": daily.get("v", 0),
                    "trade_time": trade_dt.isoformat() if trade_dt else None,
                    "traded_today": True,
                    "stale": False,
                    "age_minutes": age_minutes,
                    "session": "CRYPTO_24_7",
                }
            return prices
        except Exception as e:
            print("Crypto prices error: {}".format(e))
            return {}
# ============================================
# PORTFOLIO PERIODS (per benchmark chart)
# ============================================

async def get_portfolio_periods():
    periods = {}
    for label, period, tf in [
        ("1D", "1D", "15Min"),
        ("1W", "1W", "1D"),
        ("1M", "1M", "1D"),
        ("3M", "3M", "1D"),
        ("6M", "6M", "1D"),
        ("1Y", "1A", "1D"),
        ("YTD", "1A", "1D"),
    ]:
        url = "{}/v2/account/portfolio/history?period={}&timeframe={}".format(ALPACA_BASE, period, tf)
        async with httpx.AsyncClient(timeout=15) as client:
            try:
                r = await client.get(url, headers=HEADERS)
                if r.status_code == 200:
                    data = r.json()
                    ts = data.get("timestamp", [])
                    eq = data.get("equity", [])
                    pl = data.get("profit_loss", [])
                    plp = data.get("profit_loss_pct", [])
                    points = []
                    for i in range(len(ts)):
                        if eq[i]:
                            points.append({
                                "date": str(ts[i]) if tf == "15Min" else datetime.fromtimestamp(ts[i]).strftime("%Y-%m-%d"),
                                "equity": round(eq[i], 2),
                                "pnl": round((pl[i] or 0), 2),
                                "pnl_pct": round((plp[i] or 0) * 100, 2),
                            })
                    if points:
                        periods[label] = points
            except:
                pass
    return periods



# ============================================
# 🆕 v4.2 — MACRO BARS (per aggiornare market_regime)
# ============================================

async def get_bars_daily(symbol: str, limit: int = 60):
    """
    🆕 v4.2 — Fetcha bars daily da Alpaca IEX (gratis, live).
    Usato per aggiornare macro ETF (SPY, QQQ, VXX, TLT, ecc.)
    
    Ritorna lista di dict: [{"t": timestamp, "o": open, "h": high, "l": low, "c": close, "v": volume}]
    """
    from datetime import datetime, timedelta
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=limit + 30)  # Buffer per weekend/holidays
    
    url = (
        f"{ALPACA_DATA}/v2/stocks/bars"
        f"?symbols={symbol}"
        f"&timeframe=1Day"
        f"&start={start_date.strftime('%Y-%m-%d')}"
        f"&end={end_date.strftime('%Y-%m-%d')}"
        f"&limit={limit}"
        f"&feed=iex"
    )
    
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(url, headers=HEADERS)
            if r.status_code == 200:
                data = r.json()
                bars = data.get("bars", {}).get(symbol, [])
                return bars
    except Exception as e:
        print(f"  ⚠️ get_bars_daily error for {symbol}: {e}")
    return []


def _calc_rsi(prices, period=14):
    """Calcola RSI da lista di prezzi close."""
    if len(prices) < period + 1:
        return 50.0
    gains = []
    losses = []
    for i in range(1, len(prices)):
        diff = prices[i] - prices[i-1]
        if diff >= 0:
            gains.append(diff)
            losses.append(0)
        else:
            gains.append(0)
            losses.append(abs(diff))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return round(rsi, 2)


def _calc_ema(prices, period):
    """Calcola EMA da lista prezzi."""
    if len(prices) < period:
        return prices[-1] if prices else 0
    k = 2 / (period + 1)
    ema = sum(prices[:period]) / period
    for price in prices[period:]:
        ema = price * k + ema * (1 - k)
    return round(ema, 2)


async def fetch_macro_data_alpaca(symbols: list):
    """
    v4.3 — Fetch prezzi live via latest quotes + bars daily per RSI/EMA.
    Combina: quote latest (prezzo intraday reale) + bars daily (indicatori tecnici).
    """
    from datetime import datetime
    results = {}
    
    # STEP 1: Fetch latest quotes (prezzi REALI intraday)
    symbols_str = ",".join(symbols)
    quotes_url = f"{ALPACA_DATA}/v2/stocks/quotes/latest?symbols={symbols_str}&feed=iex"
    latest_prices = {}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(quotes_url, headers=HEADERS)
            if r.status_code == 200:
                data = r.json()
                quotes = data.get("quotes", {})
                for sym, q in quotes.items():
                    # Mid price = (bid + ask) / 2
                    bid = q.get("bp", 0)
                    ask = q.get("ap", 0)
                    if bid > 0 and ask > 0:
                        latest_prices[sym] = (bid + ask) / 2
                    elif ask > 0:
                        latest_prices[sym] = ask
                    elif bid > 0:
                        latest_prices[sym] = bid
    except Exception as e:
        print(f"  latest quotes error: {e}")
    
    # STEP 2: Fetch bars daily per RSI/EMA/change_pct
    for symbol in symbols:
        try:
            bars = await get_bars_daily(symbol, limit=60)
            
            if not bars or len(bars) < 5:
                print(f"  Not enough bars for {symbol}: {len(bars)}")
                continue
            
            closes = [b.get("c", 0) for b in bars if b.get("c")]
            if not closes:
                continue
            
            # Prezzo LIVE (quote intraday) fallback a ultimo close
            latest_price = latest_prices.get(symbol, closes[-1])
            
            prev_close = closes[-1]  # ultimo bar daily close (di ieri)
            change_pct = ((latest_price - prev_close) / prev_close * 100) if prev_close > 0 else 0
            
            if len(closes) >= 21:
                price_20d_ago = closes[-21]
                return_20d = ((latest_price - price_20d_ago) / price_20d_ago * 100) if price_20d_ago > 0 else 0
            else:
                return_20d = 0
            
            # RSI/EMA su bars daily (usa il latest_price come ultimo punto)
            closes_with_live = closes[:-1] + [latest_price]  # sostituisce ultimo close con live
            rsi = _calc_rsi(closes_with_live)
            ema20 = _calc_ema(closes_with_live, 20)
            ema50 = _calc_ema(closes_with_live, 50) if len(closes_with_live) >= 50 else ema20
            
            results[symbol] = {
                "symbol": symbol,
                "price": round(latest_price, 2),
                "change_pct": round(change_pct, 2),
                "return_20d": round(return_20d, 2),
                "rsi": rsi,
                "ema20": ema20,
                "ema50": ema50,
                "updated_at": datetime.utcnow(),
                "source": "alpaca_iex_live",
            }
            source_note = "LIVE" if symbol in latest_prices else "close"
            print(f"  {symbol}: ${latest_price:.2f} ({change_pct:+.2f}%) RSI {rsi} [{source_note}]")
        except Exception as e:
            print(f"  fetch_macro error {symbol}: {e}")
            continue
    
    return results
