
async def _send_chart(symbol, levels, quality, status):
    try:
        from app.services.chart_print import render_chart, build_caption
        from app.services.telegram_bot import send_telegram_photo
        from app.db.mongodb import get_db
        db = get_db()
        doc = await db.stock_bars.find_one({"ticker": symbol}, {"bars": {"$slice": -180}})
        bars = (doc or {}).get("bars") or []
        rendered = render_chart(symbol, bars, levels)
        img = rendered[0] if isinstance(rendered, tuple) else rendered
        if img:
            caption = build_caption(symbol, levels, quality, status)
            await send_telegram_photo(img, caption)
    except Exception as e:
        print(f"chart send error {symbol}: {e}")

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from app.agents.base_agent import BaseAgent
from app.db.mongodb import get_db
from app.services.alpaca_trader import (
    place_notional_short, place_short_brackets_after_fill,
    place_bracket_order, close_position, get_orders, cancel_order,
    get_positions, update_stop_loss,
    place_notional_buy, wait_for_fill, place_brackets_after_fill,
)
from app.services.telegram_bot import send_telegram


NON_ADOPTABLE_TICKERS = {"SPY"}
TERMINAL_ORDER_STATUSES = ("canceled", "cancelled", "expired", "rejected", "done_for_day")


class Executor(BaseAgent):
    """
    ⚡ AGENTE 4: Executor v3.1
    Esegue trade, trailing stop, notifiche Telegram, cancella ordini stale.
    v3.0 — Supporto fractional/notional:
    - BUY: place_notional_buy → wait_for_fill → place_brackets_after_fill
    - SELL: close_position (gestisce fractional nativamente)
    - SL/TP separati invece di bracket (Alpaca non supporta bracket+notional)
    v3.1 — Ordini accettati ma non ancora eseguiti registrati come pending
    e riconciliati alla pipeline successiva; posizioni orfane adottate.
    Trade Sync v5 mantenuto, ora con qty float.
    Timezone dinamico con zoneinfo.
    """

    def __init__(self):
        super().__init__("executor")

    def default_params(self) -> dict:
        return {
            "max_slippage_pct": 0.5,
            "limit_price_buffer_pct": 0.3,
            "stale_order_hours": 2,
            "trailing_stop_enabled": True,
            "trailing_activation_pct": 3.0,
            "trailing_distance_pct": 2.0,
            "notify_on_fill": True,
            "notify_on_reject": True,
            "max_retries": 2,
            "use_notional_buy": True,
            "adopt_orphan_positions": True,
        }

    def is_market_open(self) -> dict:
        """23/5 session (RTH + extended + overnight). See session_utils."""
        from app.services.session_utils import get_market_session
        return get_market_session()

    async def _cancel_stale_orders(self, params: dict) -> int:
        """
        🔧 v3.1 — Cancella SOLO ordini BUY stale (entry non eseguiti).
        Non cancella mai SL/TP di posizioni aperte (che sono ordini sell con type=stop/limit).
        """
        stale_hours = params.get("stale_order_hours", 2)
        cutoff = datetime.utcnow() - timedelta(hours=stale_hours)
        cancelled = 0
        skipped_sl_tp = 0

        orders = await get_orders(status="open", limit=50)
        if not orders:
            return 0

        for order in orders:
            side = order.get("side", "").lower()
            order_type = order.get("type", "").lower()
            # Non toccare SL/TP
            if side == "sell" and order_type in ("stop", "limit", "stop_limit", "trailing_stop"):
                skipped_sl_tp += 1
                continue
            # Solo BUY entry stale
            if side != "buy":
                continue
            created = order.get("created_at")
            if not created:
                continue
            try:
                if isinstance(created, str):
                    created_dt = datetime.fromisoformat(created.replace("Z", "+00:00")).replace(tzinfo=None)
                else:
                    created_dt = created
                if created_dt < cutoff:
                    await cancel_order(order["id"])
                    cancelled += 1
                    print(f"  Cancelled stale BUY {order.get('symbol')} ({order_type})")
            except Exception as e:
                print(f"  Cancel stale error: {e}")

        if skipped_sl_tp:
            print(f"  Skipped {skipped_sl_tp} SL/TP orders (protected)")
        return cancelled

    


    async def _ensure_brackets(self, positions: list):
        """Fractional day stop on the full qty. T1/T2/T3 stay with the APM."""
        try:
            from app.services.alpaca_trader import sync_fractional_stops
            await sync_fractional_stops()
        except Exception as e:
            print(f"  fractional stop sync error: {e}")

    async def _reconcile_pending(self, db) -> dict:
        """Riconcilia ordini pending dalla pipeline precedente."""
        result = {"filled": [], "still_pending": [], "failed": []}
        pending_docs = await db.pending_orders.find({"status": "pending"}).to_list(50)
        if not pending_docs:
            return result

        for doc in pending_docs:
            order_id = doc.get("order_id")
            symbol = doc.get("symbol")
            try:
                fill_info = await wait_for_fill(order_id, timeout_sec=5, poll_interval=0.5)
                if fill_info.get("filled"):
                    qty = fill_info["filled_qty"]
                    avg = fill_info["filled_avg_price"]
                    # Piazza SL/TP se previsti
                    tp = doc.get("take_profit")
                    sl = doc.get("stop_loss")
                    if tp and sl and qty > 0:
                        await place_brackets_after_fill(symbol, qty, tp, sl)
                    channel = str(doc.get("channel") or "").upper()
                    fields = {
                        "channel": channel,
                        "setup_type": doc.get("setup_type") or "unknown",
                        "stop_loss": doc.get("stop_loss"),
                        "target_price": doc.get("target_price"),
                        "target_t2": doc.get("target_t2"),
                        "target_t3": doc.get("target_t3"),
                    }
                    fields = {k: v for k, v in fields.items() if v not in (None, "", 0)}
                    if channel:
                        fields["channel"] = channel
                    written = await db.trade_history.update_one(
                        {"ticker": symbol, "side": "buy", "sell_linked": {"$ne": True}},
                        {"$set": fields},
                    )
                    if written.matched_count == 0:
                        await db.trade_history.insert_one({
                            "ticker": symbol,
                            "side": "buy",
                            "entry_price": avg,
                            "shares": qty,
                            "sell_linked": False,
                            "date": datetime.utcnow(),
                            "source": "executor_reconcile",
                            **fields,
                        })
                    await db.pending_orders.update_one(
                        {"_id": doc["_id"]},
                        {"$set": {"status": "filled", "filled_qty": qty, "filled_avg_price": avg, "updated_at": datetime.utcnow()}}
                    )
                    result["filled"].append({"symbol": symbol, "qty": qty, "avg": avg})
                    print(f"  ✅ Reconciled FILL {symbol}: qty={qty} @ ${avg}")
                elif fill_info.get("status") in TERMINAL_ORDER_STATUSES:
                    await db.pending_orders.update_one(
                        {"_id": doc["_id"]},
                        {"$set": {"status": fill_info["status"], "updated_at": datetime.utcnow()}}
                    )
                    result["failed"].append({"symbol": symbol, "status": fill_info["status"]})
                else:
                    result["still_pending"].append(symbol)
            except Exception as e:
                print(f"  Reconcile error {symbol}: {e}")
                result["failed"].append({"symbol": symbol, "error": str(e)})
        return result

    async def _adopt_orphan_positions(self, positions: list, db) -> list:
        """Adotta posizioni Alpaca non tracciate in trades."""
        if not positions:
            return []
        adopted = []
        for pos in positions:
            symbol = pos.get("symbol")
            if not symbol or symbol in NON_ADOPTABLE_TICKERS:
                continue
            existing = await db.trades.find_one({"ticker": symbol, "status": {"$in": ["open", "pending"]}})
            if existing:
                continue
            qty = float(pos.get("qty", 0) or 0)
            avg = float(pos.get("avg_entry_price", 0) or 0)
            if qty <= 0 or avg <= 0:
                continue
            trade_doc = {
                "ticker": symbol,
                "side": "long",
                "qty": qty,
                "entry_price": avg,
                "status": "open",
                "source": "orphan_adoption",
                "opened_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
                "notes": "Adopted from Alpaca position without local trade record",
            }
            await db.trades.insert_one(trade_doc)
            adopted.append(symbol)
            print(f"  📦 Adopted orphan {symbol}: qty={qty} @ ${avg}")
        return adopted

    async def _execute_buy(self, trade: dict, params: dict) -> dict:
        """Esegue un BUY (notional o qty) e piazza SL/TP."""
        symbol = trade.get("ticker") or trade.get("symbol")
        notional = trade.get("notional") or trade.get("notional_usd") or trade.get("dollar_amount")
        qty = trade.get("qty") or trade.get("shares")
        tp = trade.get("take_profit") or trade.get("tp")
        sl = trade.get("stop_loss") or trade.get("sl")
        limit_price = trade.get("limit_price")

        result = {"symbol": symbol, "side": "buy", "success": False}

        try:
            # Short path
            if trade.get("side") == "short" or trade.get("channel") == "SHORT":
                order = await place_notional_short(symbol, float(notional or 0))
                if not order:
                    result["error"] = "short_failed"
                    return result
                order_id = order.get("id")
                fill = await wait_for_fill(order_id, timeout_sec=20)
                result.update({"order_id": order_id, "side": "short"})
                if fill.get("filled"):
                    filled_qty = fill["filled_qty"]
                    result.update({"success": True, "filled_qty": filled_qty, "filled_avg_price": fill.get("filled_avg_price"), "status": "filled"})
                    if tp and sl and filled_qty:
                        brackets = await place_short_brackets_after_fill(symbol, filled_qty, float(tp), float(sl))
                        result["brackets"] = brackets
                else:
                    result.update({"success": True, "status": "pending", "message": "Short accepted, awaiting fill"})
                return result
            if params.get("use_notional_buy", True) and notional:
                order = await place_notional_buy(symbol, float(notional))
                if not order:
                    result["error"] = "notional_buy_failed"
                    return result
                order_id = order.get("id")
                fill = await wait_for_fill(order_id, timeout_sec=20)
                if fill.get("filled"):
                    filled_qty = fill["filled_qty"]
                    avg_price = fill["filled_avg_price"]
                    result.update({
                        "success": True,
                        "order_id": order_id,
                        "filled_qty": filled_qty,
                        "filled_avg_price": avg_price,
                        "status": "filled",
                    })
                    if tp and sl and filled_qty > 0:
                        brackets = await place_brackets_after_fill(symbol, filled_qty, float(tp), float(sl))
                        result["brackets"] = brackets
                    if str(trade.get("channel") or "").upper() == "MAX":
                        await _send_chart(symbol, {
                            "entry": avg_price,
                            "stop": sl,
                            "t1": trade.get("target_price") or tp,
                            "t2": trade.get("target_t2"),
                            "t3": trade.get("target_t3"),
                            "poc": trade.get("poc"),
                        }, trade.get("rebound_quality"), "FILLED")
                else:
                    # Pending — registra per reconcile
                    db = get_db()
                    await db.pending_orders.insert_one({
                        "order_id": order_id,
                        "symbol": symbol,
                        "side": "buy",
                        "notional": float(notional),
                        "take_profit": float(tp) if tp else None,
                        "stop_loss": float(sl) if sl else None,
                        "channel": str(trade.get("channel") or "").upper(),
                        "setup_type": trade.get("setup_type"),
                        "target_price": trade.get("target_price"),
                        "target_t2": trade.get("target_t2"),
                        "target_t3": trade.get("target_t3"),
                        "status": "pending",
                        "created_at": datetime.utcnow(),
                    })
                    result.update({
                        "success": True,
                        "order_id": order_id,
                        "status": "pending",
                        "message": "Order accepted, awaiting fill",
                    })
            elif qty:
                # Legacy path con qty
                order = await place_bracket_order(
                    symbol=symbol,
                    qty=int(qty) if float(qty) == int(float(qty)) else float(qty),
                    limit_price=limit_price or 0,
                    take_profit=float(tp) if tp else 0,
                    stop_loss=float(sl) if sl else 0,
                )
                if order:
                    result.update({
                        "success": True,
                        "order_id": order.get("id"),
                        "status": order.get("status"),
                    })
                else:
                    result["error"] = "bracket_order_failed"
            else:
                result["error"] = "no_qty_or_notional"
        except Exception as e:
            result["error"] = str(e)
            print(f"  BUY error {symbol}: {e}")

        return result


    async def _record_sell(self, trade: dict, res: dict):
        """Scrive la vendita in trade_history così compare in History."""
        symbol = res.get("symbol") or trade.get("ticker")
        if not symbol:
            return
        db = get_db()
        buy = await db.trade_history.find_one(
            {"ticker": symbol, "side": "buy", "sell_linked": {"$ne": True}},
            sort=[("date", -1)],
        )
        entry = float((buy or {}).get("entry_price") or trade.get("entry_price") or 0)
        shares = float(res.get("filled_qty") or trade.get("qty") or (buy or {}).get("shares") or 0)
        exit_price = float(res.get("filled_avg_price") or trade.get("current_price") or 0)
        pnl_pct = ((exit_price - entry) / entry * 100) if entry and exit_price else 0
        await db.trade_history.insert_one({
            "ticker": symbol,
            "side": "sell",
            "entry_price": entry,
            "exit_price": exit_price,
            "shares": shares,
            "pnl_pct": round(pnl_pct, 2),
            "pnl_dollar": round((exit_price - entry) * shares, 2) if entry and exit_price and shares else 0,
            "setup_type": (buy or {}).get("setup_type") or trade.get("setup_type") or "unknown",
            "channel": (buy or {}).get("channel") or trade.get("channel") or "",
            "reason": trade.get("reason") or trade.get("sell_reason") or "executor_sell",
            "date": datetime.utcnow(),
            "source": "executor_sell",
        })
        if buy:
            await db.trade_history.update_one({"_id": buy["_id"]}, {"$set": {"sell_linked": True}})

    async def _execute_sell(self, trade: dict) -> dict:
        """Chiude posizione (totale o parziale). SPY è la gamba del crash deploy."""
        symbol = trade.get("ticker") or trade.get("symbol")
        if symbol == "SPY":
            return {"symbol": symbol, "side": "sell", "success": False, "error": "crash_deploy_hold"}
        qty = trade.get("qty")
        result = {"symbol": symbol, "side": "sell", "success": False}

        try:
            open_orders = await get_orders(status="open", limit=100) or []
            for order in open_orders:
                if order.get("symbol") == symbol and order.get("side") == "sell" and order.get("id"):
                    await cancel_order(order["id"])
            if any(o.get("symbol") == symbol and o.get("side") == "sell" for o in open_orders):
                import asyncio
                await asyncio.sleep(0.6)
            if qty and float(qty) > 0:
                from app.services.alpaca_trader import close_position_partial
                order = await close_position_partial(symbol, float(qty))
            else:
                order = await close_position(symbol)
            if order:
                result.update({
                    "success": True,
                    "order_id": order.get("id"),
                    "status": order.get("status"),
                    "filled_qty": order.get("filled_qty"),
                })
                db = get_db()
                await db.agent_state.update_one(
                    {"_id": f"churn_{symbol}"},
                    {"$set": {"rebuy_until": datetime.utcnow() + timedelta(hours=24), "sold_at": datetime.utcnow()}},
                    upsert=True,
                )
            else:
                from app.services.alpaca_trader import LAST_ALPACA_ERROR
                result["error"] = LAST_ALPACA_ERROR or "close_failed"
        except Exception as e:
            result["error"] = str(e)
            print(f"  SELL error {symbol}: {e}")

        return result

    async def _apply_trailing_stops(self, positions: list, params: dict) -> int:
        """Aggiorna trailing stop se profitto supera activation."""
        if not params.get("trailing_stop_enabled", True):
            return 0
        activation = params.get("trailing_activation_pct", 3.0)
        distance = params.get("trailing_distance_pct", 2.0)
        updated = 0

        for pos in positions:
            symbol = pos.get("symbol")
            if symbol == "SPY":
                continue
            qty = float(pos.get("qty", 0) or 0)
            entry = float(pos.get("avg_entry_price", 0) or 0)
            current = float(pos.get("current_price") or pos.get("market_value", 0) / max(qty, 1e-9) or 0)
            if qty <= 0 or entry <= 0 or current <= 0:
                continue
            pnl_pct = ((current - entry) / entry) * 100
            if pnl_pct < activation:
                continue
            new_stop = round(current * (1 - distance / 100) + 1e-8, 2)
            # Non abbassare mai lo stop
            try:
                result = await update_stop_loss(symbol, new_stop)
                if result:
                    updated += 1
                    print(f"  📈 Trailing SL {symbol}: new_stop=${new_stop:.2f} (pnl={pnl_pct:.1f}%)")
            except Exception as e:
                print(f"  Trailing error {symbol}: {e}")
        return updated

    async def analyze(self, context: dict) -> dict:
        """Esegue buy/sell approvati, trailing, cancel stale, reconcile."""
        params = await self.get_params()
        db = get_db()

        market_status = self.is_market_open()
        is_open = market_status.get("is_open", False)

        executed_buys = []
        executed_sells = []
        failed_orders = []
        cancelled_stale = 0

        # Sempre: cancel stale + reconcile + adopt (anche se mercato chiuso)
        try:
            cancelled_stale = await self._cancel_stale_orders(params)
        except Exception as e:
            print(f"  Cancel stale error: {e}")

        try:
            reconcile = await self._reconcile_pending(db)
            for f in reconcile.get("filled", []):
                executed_buys.append(f)
                if not params.get("notify_on_fill", True):
                    continue
                symbol = f.get("symbol")
                qty = f.get("qty")
                avg = float(f.get("avg") or 0)
                if is_open:
                    msg = f"🟢 APERTO {symbol} · {qty} @ ${avg:.2f}"
                else:
                    session = market_status.get("session", "chiuso")
                    msg = f"🟡 FILL a mercato chiuso ({session}) · {symbol} · {qty} @ ${avg:.2f}"
                await send_telegram(msg)
        except Exception as e:
            print(f"  Reconcile error: {e}")

        positions = context.get("positions") or await get_positions() or []
        await self._ensure_brackets(positions)

        if params.get("adopt_orphan_positions", True):
            try:
                await self._adopt_orphan_positions(positions, db)
            except Exception as e:
                print(f"  Adopt orphan error: {e}")

        if not is_open:
            return {
                "status": "market_closed",
                "message": f"Session {market_status.get('session')} — no new orders",
                "market_status": market_status,
                "executed_buys": executed_buys,
                "executed_sells": executed_sells,
                "failed_orders": failed_orders,
                "cancelled_stale": cancelled_stale,
            }

        approved_trades = context.get("approved_trades", [])
        approved_sells = context.get("approved_sells", [])

        # Sells first
        for sell in approved_sells:
            try:
                res = await self._execute_sell(sell)
                if res.get("error") == "crash_deploy_hold":
                    continue
                if res.get("success"):
                    executed_sells.append(res)
                    await self._record_sell(sell, res)
                    if params.get("notify_on_fill"):
                        await send_telegram(f"🔴 SELL {res.get('symbol')} executed")
                else:
                    failed_orders.append(res)
                    if params.get("notify_on_reject"):
                        await send_telegram(f"❌ SELL failed {res.get('symbol')}: {res.get('error')}")
            except Exception as e:
                failed_orders.append({"symbol": sell.get("ticker"), "error": str(e)})

        # Buys
        for buy in approved_trades:
            try:
                res = await self._execute_buy(buy, params)
                if res.get("success"):
                    executed_buys.append(res)
                    channel = str(buy.get("channel") or "ALPHA").upper()
                    fields = {
                        "channel": channel,
                        "setup_type": buy.get("setup_type") or "unknown",
                        "target_price": buy.get("target_price"),
                        "target_t2": buy.get("target_t2"),
                        "target_t3": buy.get("target_t3"),
                        "target_source": buy.get("target_source"),
                        "stop_loss": buy.get("stop_loss"),
                        "runner": buy.get("runner"),
                    }
                    fields = {k: v for k, v in fields.items() if v not in (None, "", 0)}
                    fields["channel"] = channel
                    written = await db.trade_history.update_one(
                        {"ticker": res.get("symbol"), "side": "buy", "sell_linked": {"$ne": True}},
                        {"$set": fields},
                    )
                    if written.matched_count == 0 and res.get("status") == "filled":
                        await db.trade_history.insert_one({
                            "ticker": res.get("symbol"),
                            "side": "buy",
                            "entry_price": res.get("filled_avg_price"),
                            "shares": res.get("filled_qty"),
                            "sell_linked": False,
                            "date": datetime.utcnow(),
                            "source": "executor_fill",
                            **fields,
                        })
                    if params.get("notify_on_fill") and res.get("status") == "filled":
                        await send_telegram(
                            f"🟢 APERTO {res.get('symbol')} · {res.get('filled_qty')} @ ${res.get('filled_avg_price', 0):.2f}"
                        )
                else:
                    failed_orders.append(res)
                    if params.get("notify_on_reject"):
                        await send_telegram(f"❌ BUY failed {res.get('symbol')}: {res.get('error')}")
            except Exception as e:
                failed_orders.append({"symbol": buy.get("ticker"), "error": str(e)})

        # Trailing stops
        try:
            positions = await get_positions() or []
            trailing_updated = await self._apply_trailing_stops(positions, params)
        except Exception as e:
            print(f"  Trailing error: {e}")
            trailing_updated = 0

        return {
            "status": "ok",
            "executed_buys": executed_buys,
            "executed_sells": executed_sells,
            "failed_orders": failed_orders,
            "cancelled_stale": cancelled_stale,
            "trailing_updated": trailing_updated,
            "market_status": market_status,
            "message": f"Buys={len(executed_buys)} Sells={len(executed_sells)} Failed={len(failed_orders)}",
        }

    async def learn(self) -> dict:
        """Apprende fill rate e aggiusta buffer."""
        db = get_db()
        params = await self.get_params()
        recent = await db.alpaca_orders.find(
            {"side": "buy", "created_at": {"$gte": datetime.utcnow() - timedelta(days=14)}}
        ).to_list(200)
        if not recent:
            return {"message": "no recent buys"}

        filled = sum(1 for o in recent if o.get("status") == "filled")
        total = len(recent)
        fill_rate = (filled / total * 100) if total else 0

        buffer = params.get("limit_price_buffer_pct", 0.3)
        if fill_rate < 70 and buffer < 1.0:
            buffer = min(1.0, buffer + 0.1)
        elif fill_rate > 90 and buffer > 0.1:
            buffer = max(0.1, buffer - 0.05)

        params["limit_price_buffer_pct"] = round(buffer, 2)
        await self.save_params(params)
        await self.save_performance({"fill_rate": round(fill_rate, 1), "buffer": buffer})
        print(f"⚡ Executor LEARN: fill_rate={fill_rate:.1f}%, buffer={buffer}%")
        return {"fill_rate": round(fill_rate, 1), "buffer": buffer}
