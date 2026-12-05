from datetime import datetime, timedelta
from app.agents.base_agent import BaseAgent
from app.db.mongodb import get_db


class RiskManager(BaseAgent):
    """
    Risk Manager v4.2 — restored working core + metals sleeve (GLD/SLV max 10%).
    Full DPS/Kelly path to be re-merged; this version keeps pipeline bootable.
    """

    def __init__(self):
        super().__init__(name="risk_manager", version="2.0")

    def default_params(self) -> dict:
        return {
            "risk_pct_per_trade": 2.0,
            "max_position_pct": 20.0,
            "max_positions": 5,
            "max_per_sector": 2,
            "position_sizing_mode": "notional",
            "position_size_pct": 20.0,
            "fractionable_only": True,
            "min_notional_per_trade": 100.0,
            "min_risk_reward": 1.5,
            "ideal_risk_reward": 2.0,
            "daily_loss_limit_pct": -3.0,
            "weekly_loss_limit_pct": -5.0,
            "drawdown_reduce_pct": -3.0,
            "drawdown_stop_pct": -5.0,
            "min_cash_reserve_pct": 10.0,
            "dps_enabled": True,
            "kelly_enabled": True,
            "kelly_min_trades": 20,
            "kelly_fractional_factor": 0.25,
            "max_live_enabled": False,
            "max_live_slots": 4,
            "max_min_risk_reward": 1.0,
            "trend_live_enabled": False,
            "trend_live_slots": 4,
            "trend_min_risk_reward": 0.0,
            "max_metals_pct": 10.0,
            "metals_enabled": True,
        }

    async def _check_loss_limits(self, account: dict, params: dict) -> dict:
        equity = float(account.get("equity", 0))
        last_equity = float(account.get("last_equity", equity))
        daily_pnl = equity - last_equity
        daily_pnl_pct = (daily_pnl / last_equity * 100) if last_equity > 0 else 0
        drawdown_reduce = params.get("drawdown_reduce_pct", -3.0)
        drawdown_stop = params.get("drawdown_stop_pct", -5.0)
        daily_limit = params.get("daily_loss_limit_pct", -3.0)
        trading_status = "allowed"
        status_reason = "Normal"
        exposure_modifier = 1.0
        if daily_pnl_pct <= drawdown_stop:
            trading_status = "stopped"
            status_reason = f"Loss limit hit: daily={daily_pnl_pct:.1f}%"
            exposure_modifier = 0.0
        elif daily_pnl_pct <= drawdown_reduce:
            trading_status = "reduced"
            status_reason = f"Reducing exposure: daily={daily_pnl_pct:.1f}%"
            exposure_modifier = 0.5
        elif daily_pnl_pct <= daily_limit * 0.7:
            trading_status = "caution"
            status_reason = f"Approaching limits: daily={daily_pnl_pct:.1f}%"
            exposure_modifier = 0.75
        return {
            "status": trading_status,
            "reason": status_reason,
            "exposure_modifier": exposure_modifier,
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "weekly_pnl_pct": 0.0,
        }

    async def analyze(self, context: dict) -> dict:
        params = await self.get_params()
        market_ctx = context.get("market_context", {}) or {}
        candidates = context.get("buy_candidates", []) or []
        sell_signals = context.get("sell_signals", []) or []
        account = context.get("account", {}) or {}
        positions = context.get("positions", []) or []
        equity = float(account.get("equity", 0) or 0)
        cash = float(account.get("cash", 0) or 0)
        if equity <= 0:
            return {
                "error": "No equity data",
                "approved_trades": [],
                "rejected_trades": [],
                "approved_sells": sell_signals,
            }

        loss_check = await self._check_loss_limits(account, params)
        if loss_check.get("status") == "stopped":
            return {
                "approved_trades": [],
                "rejected_trades": [{**c, "reason": loss_check["reason"]} for c in candidates],
                "approved_sells": sell_signals,
                "risk_report": {"loss_check": loss_check, "equity": equity},
            }

        regime_multiplier = float(market_ctx.get("exposure_multiplier", 0.5) or 0.5)
        final_multiplier = regime_multiplier * float(loss_check.get("exposure_modifier", 1.0))
        max_positions = int(params.get("max_positions", 5))
        min_notional = float(params.get("min_notional_per_trade", 100.0))
        position_size_pct = float(params.get("position_size_pct", 20.0)) * final_multiplier
        max_metals_pct = float(params.get("max_metals_pct", 10.0))
        metals_enabled = bool(params.get("metals_enabled", True))
        min_rr = float(params.get("min_risk_reward", 1.5))

        metals_mv = 0.0
        for p in positions:
            if p.get("symbol") in ("GLD", "SLV"):
                try:
                    metals_mv += abs(float(p.get("market_value") or 0))
                except Exception:
                    pass

        approved_trades = []
        rejected_trades = []
        open_symbols = {p.get("symbol") for p in positions}

        for c in candidates:
            ticker = c.get("ticker")
            if not ticker:
                continue
            if ticker in open_symbols:
                rejected_trades.append({**c, "reason": "Already open"})
                continue
            if len(positions) + len(approved_trades) >= max_positions:
                rejected_trades.append({**c, "reason": "Max positions reached"})
                continue

            rr = float(c.get("risk_reward") or 0)
            if rr and rr < min_rr and c.get("channel") not in ("MAX", "TREND"):
                rejected_trades.append({**c, "reason": f"R/R too low: {rr} < {min_rr}"})
                continue

            notional = equity * (position_size_pct / 100.0)
            if metals_enabled and ticker in ("GLD", "SLV"):
                approved_metals = sum(
                    float(t.get("notional_usd") or 0)
                    for t in approved_trades
                    if t.get("ticker") in ("GLD", "SLV")
                )
                room = max(0.0, equity * (max_metals_pct / 100.0) - metals_mv - approved_metals)
                if room < min_notional:
                    rejected_trades.append({**c, "reason": f"Metals sleeve full (max {max_metals_pct}%)"})
                    continue
                if notional > room:
                    notional = room
                    print(f"  metals clamp {ticker}: ${notional:.0f} (room ${room:.0f})")

            if notional < min_notional:
                rejected_trades.append({**c, "reason": "Below min notional"})
                continue

            approved_trades.append({
                **c,
                "notional_usd": round(notional, 2),
                "sizing_mode": "notional",
                "approved": True,
                "pct_of_equity": round(notional / equity * 100, 2),
                "sector": c.get("sector") or ("METALS" if ticker in ("GLD", "SLV") else "UNKNOWN"),
            })

        return {
            "approved_trades": approved_trades,
            "rejected_trades": rejected_trades,
            "approved_sells": sell_signals,
            "risk_report": {
                "equity": round(equity, 2),
                "cash": round(cash, 2),
                "metals_mv": round(metals_mv, 2),
                "max_metals_pct": max_metals_pct,
                "metals_enabled": metals_enabled,
                "loss_check": loss_check,
                "final_multiplier": round(final_multiplier, 3),
                "mode": "restored_with_metals_sleeve",
            },
        }

    async def learn(self) -> dict:
        return {"status": "ok", "message": "risk learn: full history path pending re-merge"}
