"""
🎯 AGENTE 5: Adaptive Position Manager (APM) v1.7 — restored for 23/5
Gestisce le posizioni aperte in modo ADATTIVO.
force=True bypasses the interval timer (used by positions-tick / internal scheduler).
"""
from datetime import datetime, timedelta
from app.agents.base_agent import BaseAgent
from app.db.mongodb import get_db
from app.services.alpaca_trader import (
    close_position, close_position_partial, update_stop_loss, get_positions, get_latest_price
)
from app.services.telegram_bot import send_telegram


class AdaptivePositionManager(BaseAgent):
    def __init__(self):
        super().__init__("adaptive_position_manager")
        self._current_market_regime = "NEUTRAL"
        self._current_market_confidence = 50

    def default_params(self) -> dict:
        return {
            "apm_enabled": True,
            "check_interval_minutes": 30,
            "urgent_check_enabled": True,
            "max_loss_pct": -8.0,
            "scale_out_enabled": True,
            "tighten_stop_enabled": True,
            "min_confluence_to_hold": 40,
            "telegram_alerts": True,
        }

    async def check_urgent_triggers(self, context: dict) -> dict:
        """Controlli urgenti: max loss, hard SL software. Gira anche fuori RTH."""
        params = await self.get_params()
        if not params.get("urgent_check_enabled", True):
            return {"status": "disabled", "actions_taken": []}

        positions = context.get("positions") or []
        if not positions:
            return {"status": "no_positions", "actions_taken": []}

        actions_taken = []
        max_loss = params.get("max_loss_pct", -8.0)

        for pos in positions:
            symbol = pos.get("symbol")
            pnl_pct = float(pos.get("unrealized_plpc", 0) or 0) * 100
            if not symbol:
                continue
            # Hard max loss exit
            if pnl_pct <= max_loss:
                try:
                    result = await close_position(symbol)
                    if result:
                        actions_taken.append({
                            "ticker": symbol,
                            "action": "URGENT_EXIT",
                            "reason": f"max_loss {pnl_pct:.1f}% <= {max_loss}%",
                            "pnl_pct": pnl_pct,
                        })
                        print(f"  🚨 APM URGENT EXIT {symbol}: pnl={pnl_pct:.1f}%")
                except Exception as e:
                    print(f"  APM urgent exit error {symbol}: {e}")

        return {
            "status": "ok",
            "actions_taken": actions_taken,
            "checked": len(positions),
        }

    async def _should_run_now(self, params: dict) -> dict:
        """Timer check — skipped when force=True."""
        interval = params.get("check_interval_minutes", 30)
        db = get_db()
        state = await db.auto_trader.find_one({"_id": "apm_state"}) or {}
        last = state.get("last_run")
        if not last:
            return {"run": True, "reason": "first_run"}
        try:
            if isinstance(last, str):
                last_dt = datetime.fromisoformat(last.replace("Z", "+00:00")).replace(tzinfo=None)
            else:
                last_dt = last
            elapsed = (datetime.utcnow() - last_dt).total_seconds() / 60
            if elapsed >= interval:
                return {"run": True, "reason": f"elapsed {elapsed:.0f}m >= {interval}m"}
            return {
                "run": False,
                "reason": f"timer: {elapsed:.0f}m / {interval}m",
                "next_check": (last_dt + timedelta(minutes=interval)).isoformat(),
            }
        except Exception:
            return {"run": True, "reason": "parse_error"}

    async def analyze(self, context: dict) -> dict:
        """Analizza posizioni. force=True bypassa il timer (positions-tick 23/5)."""
        db = get_db()
        params = await self.get_params()

        if not params.get("apm_enabled", True):
            return {"status": "disabled", "message": "APM is disabled in settings", "actions_taken": []}

        market_ctx = context.get("market_context", {})
        self._current_market_regime = market_ctx.get("market_regime", "NEUTRAL")
        self._current_market_confidence = market_ctx.get("regime_confidence", 50)

        positions = context.get("positions", [])
        if not positions:
            return {"status": "no_positions", "message": "No positions to analyze", "decisions": [], "actions_taken": []}

        # force=True → positions-tick / internal scheduler (bypass interval)
        if not context.get("force"):
            should_run = await self._should_run_now(params)
            if not should_run["run"]:
                return {
                    "status": "skipped_timer",
                    "message": should_run["reason"],
                    "next_check": should_run.get("next_check"),
                    "decisions": [],
                    "actions_taken": [],
                }

        decisions = []
        actions_taken = []

        for pos in positions:
            symbol = pos.get("symbol")
            current_price = float(pos.get("current_price", 0) or 0)
            entry_price = float(pos.get("avg_entry_price", 0) or 0)
            pnl_pct = float(pos.get("unrealized_plpc", 0) or 0) * 100
            if not symbol or entry_price <= 0:
                continue

            decision = "HOLD"
            reason = f"pnl={pnl_pct:.1f}%"

            # Soft exit on deep loss if urgent didn't catch it
            max_loss = params.get("max_loss_pct", -8.0)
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

        # Persist last run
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
