from app.services.structure_targets import rr_decision
"""
Adaptive Position Manager — post-entry risk management.
Persists flat decision docs for the APM timeline UI.
"""
from datetime import datetime, timedelta

from app.agents.base_agent import BaseAgent
from app.db.mongodb import get_db
from app.services.alpaca_trader import close_position, get_positions
from app.services.telegram_bot import send_telegram


class AdaptivePositionManager(BaseAgent):
    def __init__(self):
        super().__init__(name="adaptive_position_manager", version="2.1")

    def default_params(self) -> dict:
        return {
            "apm_enabled": True,
            "apm_check_interval_hours": 3,
            "max_loss_pct": -8.0,
            "telegram_alerts": True,
            "tighten_stop_enabled": True,
        }

    async def check_urgent_triggers(self, context: dict) -> dict:
        """Controlli urgenti: max loss, hard SL software. Gira anche fuori RTH."""
        params = await self.get_params()
        if not params.get("apm_enabled", True):
            return {"status": "disabled", "actions": []}

        positions = context.get("positions") or await get_positions() or []
        max_loss = float(params.get("max_loss_pct", -8.0))
        actions = []

        for pos in positions:
            symbol = pos.get("symbol") or pos.get("ticker")
            entry_price = float(pos.get("avg_entry_price", 0) or 0)
            current_price = float(pos.get("current_price", 0) or 0)
            pnl_pct = float(pos.get("unrealized_plpc", 0) or 0) * 100
            if not symbol or entry_price <= 0 or symbol == "SPY":
                continue
            # Structure RR check
            stop = float(pos.get("stop_loss") or entry_price * 0.92)
            t1 = float(pos.get("target_price") or entry_price * 1.08)
            t2 = float(pos.get("target_t2") or entry_price * 1.15)
            rr = rr_decision(entry_price, current_price, stop, t1, t2)
            if rr["action"] == "close" and pnl_pct > 0:
                try:
                    result = await close_position(symbol)
                    if result:
                        decision = "EXIT"
                        reason = f"rr_close {rr['reason']} r={rr.get('r_now')}"
                        actions_taken.append({"ticker": symbol, "action": "EXIT", "reason": reason})
                        decisions.append({"ticker": symbol, "decision": decision, "reason": reason, "rr": rr})
                        continue
                except Exception:
                    pass
            if pnl_pct <= max_loss:
                try:
                    result = await close_position(symbol)
                    if result:
                        actions.append({
                            "ticker": symbol,
                            "action": "EXIT",
                            "reason": f"max_loss {pnl_pct:.1f}% <= {max_loss}%",
                            "pnl_pct": pnl_pct,
                        })
                        print(f"  🚨 APM URGENT EXIT {symbol}: pnl={pnl_pct:.1f}%")
                except Exception as e:
                    print(f"  APM urgent exit error {symbol}: {e}")

        return {"status": "ok", "actions": actions}

    async def _should_run_now(self, params: dict) -> dict:
        """Timer check — skipped when force=True."""
        db = get_db()
        state = await db.auto_trader.find_one({"_id": "apm_state"}) or {}
        last = state.get("last_run")
        if not last:
            return {"run": True, "reason": "first_run"}
        try:
            if isinstance(last, str):
                last_dt = datetime.fromisoformat(last.replace("Z", ""))
            else:
                last_dt = last
            interval_h = float(params.get("apm_check_interval_hours", 3))
            elapsed = (datetime.utcnow() - last_dt).total_seconds() / 60.0
            interval_m = interval_h * 60.0
            if elapsed >= interval_m:
                return {"run": True, "reason": f"elapsed {elapsed:.0f}m >= {interval_m:.0f}m"}
            return {
                "run": False,
                "reason": f"timer: {elapsed:.0f}m / {interval_m:.0f}m",
            }
        except Exception:
            return {"run": True, "reason": "parse_error"}

    async def analyze(self, context: dict) -> dict:
        params = await self.get_params()
        if not params.get("apm_enabled", True):
            return {"status": "disabled", "decisions": [], "actions_taken": []}

        force = bool(context.get("force") or context.get("force_apm"))
        positions = context.get("positions") or await get_positions() or []
        if not positions:
            return {
                "status": "no_positions",
                "message": "No positions to analyze",
                "decisions": [],
                "actions_taken": [],
            }

        if not force:
            should_run = await self._should_run_now(params)
            if not should_run.get("run"):
                return {
                    "status": "skipped",
                    "message": should_run["reason"],
                    "decisions": [],
                    "actions_taken": [],
                }

        decisions = []
        actions_taken = []
        max_loss = float(params.get("max_loss_pct", -8.0))

        for pos in positions:
            symbol = pos.get("symbol") or pos.get("ticker")
            current_price = float(pos.get("current_price", 0) or 0)
            entry_price = float(pos.get("avg_entry_price", 0) or 0)
            pnl_pct = float(pos.get("unrealized_plpc", 0) or 0) * 100
            if not symbol or entry_price <= 0 or symbol == "SPY":
                continue

            decision = "HOLD"
            reason = f"pnl={pnl_pct:.1f}%"

            # Structure RR check
            stop = float(pos.get("stop_loss") or entry_price * 0.92)
            t1 = float(pos.get("target_price") or entry_price * 1.08)
            t2 = float(pos.get("target_t2") or entry_price * 1.15)
            rr = rr_decision(entry_price, current_price, stop, t1, t2)
            if rr["action"] == "close" and pnl_pct > 0:
                try:
                    result = await close_position(symbol)
                    if result:
                        decision = "EXIT"
                        reason = f"rr_close {rr['reason']} r={rr.get('r_now')}"
                        actions_taken.append({"ticker": symbol, "action": "EXIT", "reason": reason, "pnl_pct": pnl_pct})
                        decisions.append({"ticker": symbol, "decision": decision, "reason": reason, "pnl_pct": pnl_pct, "entry": entry_price, "current": current_price, "rr": rr})
                        continue
                except Exception:
                    pass

            if pnl_pct <= max_loss:
                try:
                    result = await close_position(symbol)
                    if result:
                        decision = "EXIT"
                        reason = f"max_loss {pnl_pct:.1f}%"
                        actions_taken.append({
                            "ticker": symbol,
                            "action": "EXIT",
                            "reason": reason,
                            "pnl_pct": pnl_pct,
                        })
                except Exception as e:
                    reason = f"exit_failed: {e}"

            decisions.append({
                "ticker": symbol,
                "decision": decision,
                "reason": reason,
                "pnl_pct": pnl_pct,
                "entry": entry_price,
                "current": current_price,
            })

        db = get_db()

        try:
            col = db["agent_decisions_adaptive_position_manager"]
            docs = []
            now = datetime.utcnow()
            action_tickers = {a["ticker"] for a in actions_taken}
            for d in decisions:
                docs.append({
                    "ticker": d.get("ticker"),
                    "decision": d.get("decision"),
                    "reason": d.get("reason"),
                    "current_pnl_pct": d.get("pnl_pct"),
                    "pnl_pct": d.get("pnl_pct"),
                    "action_taken": d.get("ticker") in action_tickers and d.get("decision") != "HOLD",
                    "entry": d.get("entry"),
                    "current": d.get("current"),
                    "created_at": now,
                    "agent": "adaptive_position_manager",
                })
            if docs:
                await col.insert_many(docs)
        except Exception as e:
            print(f"  APM decisions persist error: {e}")

        try:
            await db.auto_trader.update_one(
                {"_id": "apm_state"},
                {"$set": {"last_run": datetime.utcnow().isoformat(), "decisions_count": len(decisions)}},
                upsert=True,
            )
        except Exception as e:
            print(f"  APM state write error: {e}")

        if actions_taken and params.get("telegram_alerts", True):
            try:
                msg = "APM actions:\n" + "\n".join(
                    f"{a['action']} {a['ticker']}: {a.get('reason','')}" for a in actions_taken
                )
                await send_telegram(msg)
            except Exception:
                pass

        return {
            "status": "ok",
            "actions_taken": actions_taken,
            "decisions": decisions,
            "summary": {
                "positions": len(positions),
                "actions": len(actions_taken),
                "holds": sum(1 for d in decisions if d["decision"] == "HOLD"),
            },
        }

    async def learn(self) -> dict:
        return {"status": "ok", "message": "APM learn placeholder — full logic restored next"}
