from datetime import datetime, timedelta
from app.agents.base_agent import BaseAgent
from app.db.mongodb import get_db
from app.agents.risk_shadow import build_max_risk_shadow


class RiskManager(BaseAgent):
    """Risk Manager: DPS + Kelly + Max shadow + metals sleeve 10%."""

    def __init__(self):
        super().__init__(name="risk_manager", version="2.2")

    def default_params(self) -> dict:
        return {
            "risk_pct_per_trade": 2.0,
            "max_position_pct": 20.0,
            "max_positions": 999,
            "max_per_sector": 999,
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
            "dps_rr_ideal": 2.5,
            "dps_ml_ideal": 75.0,
            "dps_conf_ideal": 55.0,
            "dps_max_multiplier": 1.6,
            "dps_min_multiplier": 0.5,
            "dps_aggressiveness": 1.0,
            "kelly_enabled": True,
            "kelly_min_trades": 20,
            "kelly_fractional_factor": 0.25,
            "max_live_enabled": True,
            "max_live_slots": 999,
            "max_min_risk_reward": 1.0,
            "trend_live_enabled": False,
            "trend_live_slots": 999,
            "trend_min_risk_reward": 0.0,
            "max_metals_pct": 10.0,
            "short_enabled": True,
            "short_slots": 999,
            "short_max_pct": 5.0,
            "metals_enabled": True,
        }

    async def _check_loss_limits(self, account: dict, params: dict) -> dict:
        db = get_db()
        equity = float(account.get("equity", 0))
        last_equity = float(account.get("last_equity", equity))
        daily_pnl = equity - last_equity
        daily_pnl_pct = (daily_pnl / last_equity * 100) if last_equity > 0 else 0
        week_ago = datetime.utcnow() - timedelta(days=7)
        weekly_trades = await db.trade_history.find({
            "date": {"$gte": week_ago}, "side": "sell",
        }).to_list(500)
        weekly_pnl_dollar = sum(t.get("pnl_dollar", 0) for t in weekly_trades)
        weekly_pnl_pct = (weekly_pnl_dollar / equity * 100) if equity > 0 else 0
        daily_limit = params.get("daily_loss_limit_pct", -3.0)
        drawdown_reduce = params.get("drawdown_reduce_pct", -3.0)
        drawdown_stop = params.get("drawdown_stop_pct", -5.0)
        trading_status, status_reason, exposure_modifier = "allowed", "Normal", 1.0
        if daily_pnl_pct <= drawdown_stop or weekly_pnl_pct <= drawdown_stop:
            trading_status, status_reason, exposure_modifier = "stopped", f"Loss limit hit: daily={daily_pnl_pct:.1f}%, weekly={weekly_pnl_pct:.1f}%", 0.0
        elif daily_pnl_pct <= drawdown_reduce or weekly_pnl_pct <= drawdown_reduce:
            trading_status, status_reason, exposure_modifier = "reduced", f"Reducing exposure: daily={daily_pnl_pct:.1f}%, weekly={weekly_pnl_pct:.1f}%", 0.5
        elif daily_pnl_pct <= daily_limit * 0.7:
            trading_status, status_reason, exposure_modifier = "caution", f"Approaching limits: daily={daily_pnl_pct:.1f}%", 0.75
        return {"status": trading_status, "reason": status_reason, "exposure_modifier": exposure_modifier,
                "daily_pnl_pct": round(daily_pnl_pct, 2), "weekly_pnl_pct": round(weekly_pnl_pct, 2)}

    def _calc_smart_multiplier(self, candidate: dict, params: dict) -> dict:
        if not params.get("dps_enabled", True):
            return {"multiplier": 1.0, "breakdown": "DPS disabled"}
        rr_ideal = params.get("dps_rr_ideal", 2.5)
        ml_ideal = params.get("dps_ml_ideal", 75.0)
        conf_ideal = params.get("dps_conf_ideal", 55.0)
        max_mult = params.get("dps_max_multiplier", 1.6)
        min_mult = params.get("dps_min_multiplier", 0.5)
        aggressiveness = params.get("dps_aggressiveness", 1.0)
        rr = candidate.get("risk_reward", 1.0) or 1.0
        ml_score = candidate.get("ml_score", 50) or 50
        if ml_score > 0 and ml_score <= 1.0:
            ml_score = ml_score * 100
        confluence = candidate.get("confluence", 40) or 40
        rr_mult = max(0.5, min(1.4, 0.4 + (rr / rr_ideal if rr_ideal else 1) * 0.6))
        ml_mult = max(0.7, min(1.3, 0.5 + (ml_score / ml_ideal if ml_ideal else 1) * 0.5)) if ml_score > 0 else 1.0
        conf_mult = max(0.7, min(1.3, 0.5 + (confluence / conf_ideal if conf_ideal else 1) * 0.5))
        combined = 1.0 + (rr_mult * ml_mult * conf_mult - 1.0) * aggressiveness
        final_mult = max(min_mult, min(max_mult, combined))
        return {"multiplier": round(final_mult, 3),
                "breakdown": f"R/R {rr:.2f}->{rr_mult:.2f}x | ML {ml_score:.0f}%->{ml_mult:.2f}x | Conf {confluence:.0f}->{conf_mult:.2f}x | Final {final_mult:.2f}x"}

    async def _calc_kelly_multiplier(self, params: dict, market_ctx: dict) -> dict:
        db = get_db()
        if not params.get("kelly_enabled", True):
            return {"combined": 1.0, "reason": "Kelly disabled"}
        min_trades = params.get("kelly_min_trades", 20)
        trades = await db.trade_history.find({"side": "sell", "pnl_pct": {"$exists": True}}).sort("date", -1).limit(100).to_list(100)
        if len(trades) < min_trades:
            return {"combined": 1.0, "reason": f"Kelly skipped: {len(trades)}<{min_trades}"}
        wins = [t for t in trades if t.get("pnl_pct", 0) > 0]
        losses = [t for t in trades if t.get("pnl_pct", 0) <= 0]
        if not wins or not losses:
            return {"combined": 1.0, "reason": "Kelly skipped: no wins/losses"}
        win_rate = len(wins) / len(trades)
        avg_win = sum(t.get("pnl_pct", 0) for t in wins) / len(wins)
        avg_loss = abs(sum(t.get("pnl_pct", 0) for t in losses) / len(losses))
        if avg_win <= 0 or avg_loss <= 0:
            return {"combined": 1.0, "reason": "Kelly skipped: invalid avgs"}
        kelly_pct = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
        fractional_kelly = max(0, kelly_pct * params.get("kelly_fractional_factor", 0.25))
        if fractional_kelly <= 0:
            kelly_mult = 0.5
        elif fractional_kelly < 0.05:
            kelly_mult = 0.5 + (fractional_kelly / 0.05) * 0.5
        elif fractional_kelly < 0.15:
            kelly_mult = 1.0 + ((fractional_kelly - 0.05) / 0.10) * 0.5
        else:
            kelly_mult = 1.5
        vol = market_ctx.get("volatility_regime", "NORMAL")
        vix_mult = {"LOW": 1.0, "NORMAL": 1.0, "HIGH": 0.85, "EXTREME": 0.7}.get(vol, 1.0)
        return {"combined": round(kelly_mult * vix_mult, 3), "kelly_mult": round(kelly_mult, 3),
                "volatility_mult": round(vix_mult, 3),
                "reason": f"Kelly {fractional_kelly*100:.1f}% -> {kelly_mult:.2f}x | Vol {vol} -> {vix_mult:.2f}x"}

    def _calc_position_size_notional(self, price, stop_loss, equity, available_capital,
                                      risk_per_trade_usd, position_size_pct, min_notional):
        if price <= 0 or stop_loss <= 0:
            return {"notional_usd": 0, "reason": "Invalid price/stop"}
        stop_loss_pct = abs(price - stop_loss) / price * 100
        if stop_loss_pct <= 0.1:
            return {"notional_usd": 0, "reason": "Stop loss too close"}
        notional_usd = max(0, min(
            equity * (position_size_pct / 100),
            risk_per_trade_usd / (stop_loss_pct / 100),
            available_capital * 0.95,
        ))
        if notional_usd < min_notional:
            return {"notional_usd": 0, "reason": f"Below min notional (${notional_usd:.0f})"}
        return {"notional_usd": round(notional_usd, 2), "estimated_shares": round(notional_usd / price, 4),
                "stop_loss_pct": round(stop_loss_pct, 2),
                "pct_of_equity": round((notional_usd / equity) * 100, 2) if equity > 0 else 0}

    async def _raise_slot_caps(self, params: dict) -> dict:
        """Lift the old live caps. A saved param beats the code default, so this is the raise."""
        floors = {
            "max_positions": 999,
            "max_live_slots": 999,
            "trend_live_slots": 999,
            "short_slots": 999,
        }
        changed = False
        for key, floor in floors.items():
            if int(params.get(key, 0) or 0) < floor:
                params[key] = floor
                changed = True
        if changed:
            await self.save_params(params, reason="raise_slot_caps")
        return params

    async def analyze(self, context: dict) -> dict:
        params = await self._raise_slot_caps(await self.get_params())
        market_ctx = context.get("market_context", {}) or {}
        candidates = context.get("buy_candidates", []) or []
        sell_signals = context.get("sell_signals", []) or []
        account = context.get("account", {}) or {}
        positions = context.get("positions", []) or []
        equity = float(account.get("equity", 0) or 0)
        cash = float(account.get("cash", 0) or 0)
        buying_power = float(account.get("buying_power", 0) or 0)
        if equity <= 0:
            return {"error": "No equity data", "approved_trades": [], "rejected_trades": [], "approved_sells": sell_signals}

        loss_check = await self._check_loss_limits(account, params)
        if loss_check.get("status") == "stopped":
            return {"approved_trades": [], "rejected_trades": [{**c, "reason": loss_check["reason"]} for c in candidates],
                    "approved_sells": sell_signals, "risk_report": {"loss_check": loss_check, "equity": equity}}

        regime_multiplier = float(market_ctx.get("exposure_multiplier", 0.5) or 0.5)
        final_multiplier = regime_multiplier * float(loss_check.get("exposure_modifier", 1.0))
        kelly = await self._calc_kelly_multiplier(params, market_ctx)
        kelly_multiplier = float(kelly.get("combined", 1.0))

        db = get_db()
        max_live_enabled = bool(params.get("max_live_enabled", True))
        max_live_slots = int(params.get("max_live_slots", 6)) if max_live_enabled else 0
        trend_live_enabled = bool(params.get("trend_live_enabled", False))
        trend_live_slots = int(params.get("trend_live_slots", 4)) if trend_live_enabled else 0
        open_symbols_list = [p.get("symbol") for p in positions if p.get("symbol")]
        open_max_positions = open_trend_positions = 0
        if open_symbols_list:
            open_max_tickers = await db.trade_history.distinct(
                "ticker", {"side": "buy", "channel": "MAX", "sell_linked": {"$ne": True}, "ticker": {"$in": open_symbols_list}})
            open_max_positions = len(open_max_tickers or [])
            open_trend_tickers = await db.trade_history.distinct(
                "ticker", {"side": "buy", "channel": "TREND", "sell_linked": {"$ne": True}, "ticker": {"$in": open_symbols_list}})
            open_trend_positions = len(open_trend_tickers or [])

        max_positions = int(params.get("max_positions", 5))
        max_per_sector = int(params.get("max_per_sector", 2))
        min_notional = float(params.get("min_notional_per_trade", 100.0))
        position_size_pct = float(params.get("position_size_pct", 20.0)) * final_multiplier
        risk_pct = float(params.get("risk_pct_per_trade", 2.0)) / 100
        max_pos_pct = float(params.get("max_position_pct", 20.0)) / 100
        min_rr = float(params.get("min_risk_reward", 1.5))
        min_cash_reserve = float(params.get("min_cash_reserve_pct", 10.0)) / 100
        max_metals_pct = float(params.get("max_metals_pct", 10.0))
        metals_enabled = bool(params.get("metals_enabled", True))
        risk_per_trade_usd = equity * risk_pct * final_multiplier
        available_buying_power = max(0.0, min(buying_power, cash - equity * min_cash_reserve))

        assets_all = await db.assets.find({}, {"ticker": 1, "sector_code": 1}).to_list(500)
        ticker_to_sector = {a["ticker"]: a.get("sector_code", "UNKNOWN") for a in assets_all}
        sector_counts = {}
        for p in positions:
            sec = ticker_to_sector.get(p.get("symbol"), "UNKNOWN")
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

        metals_mv = sum(abs(float(p.get("market_value") or 0)) for p in positions if p.get("symbol") in ("GLD", "SLV"))
        open_symbols = {p.get("symbol") for p in positions}
        approved_trades, rejected_trades = [], []

        for c in candidates:
            ticker = c.get("ticker")
            if not ticker:
                continue
            if ticker in open_symbols:
                rejected_trades.append({**c, "reason": "Already open"}); continue
            if c.get("conditional"):
                rejected_trades.append({**c, "reason": "Max waiting for trigger"}); continue
            block = await db.agent_state.find_one({"_id": f"churn_{ticker}"})
            rebuy_until = (block or {}).get("rebuy_until")
            if rebuy_until and rebuy_until > datetime.utcnow():
                rejected_trades.append({**c, "reason": "Sold in the last 24h"}); continue
            if len(positions) + len(approved_trades) >= max_positions:
                rejected_trades.append({**c, "reason": "Max positions reached"}); continue

            channel = c.get("channel")
            if channel == "MAX" and max_live_enabled:
                if open_max_positions + sum(1 for t in approved_trades if t.get("channel") == "MAX") >= max_live_slots:
                    rejected_trades.append({**c, "reason": f"MAX live slots full ({max_live_slots})"}); continue
            if channel == "TREND" and trend_live_enabled:
                if open_trend_positions + sum(1 for t in approved_trades if t.get("channel") == "TREND") >= trend_live_slots:
                    rejected_trades.append({**c, "reason": f"TREND live slots full ({trend_live_slots})"}); continue
            if channel == "SHORT":
                short_slots = int(params.get("short_slots", 2))
                short_max_pct = float(params.get("short_max_pct", 5.0))
                open_shorts = sum(1 for p in positions if float(p.get("qty") or 0) < 0)
                if open_shorts + sum(1 for t in approved_trades if t.get("channel") == "SHORT") >= short_slots:
                    rejected_trades.append({**c, "reason": f"SHORT slots full ({short_slots})"}); continue
                short_mv = sum(abs(float(p.get("market_value") or 0)) for p in positions if float(p.get("qty") or 0) < 0)
                short_room = max(0.0, equity * (short_max_pct / 100.0) - short_mv)
                if short_room < 100:
                    rejected_trades.append({**c, "reason": f"SHORT sleeve full ({short_max_pct}%)"}); continue

            sector = ticker_to_sector.get(ticker, c.get("sector") or "UNKNOWN")
            # Nessun tetto per settore: la scelta la fa il ranking, non un numero fisso.

            rr = float(c.get("risk_reward") or 0)
            required_rr = min_rr
            if channel == "MAX":
                required_rr = float(params.get("max_min_risk_reward", 1.0))
            elif channel == "TREND":
                required_rr = float(params.get("trend_min_risk_reward", 0.0))
            if rr and rr < required_rr:
                rejected_trades.append({**c, "reason": f"R/R too low: {rr} < {required_rr}"}); continue

            price = float(c.get("price") or c.get("entry_price") or 0)
            stop_loss = float(c.get("stop_loss") or c.get("invalidation_price") or 0)
            if price <= 0:
                rejected_trades.append({**c, "reason": "Invalid price"}); continue

            dps = self._calc_smart_multiplier(c, params)
            dynamic_size_pct = position_size_pct * dps["multiplier"] * kelly_multiplier

            if stop_loss > 0:
                sizing = self._calc_position_size_notional(
                    price=price, stop_loss=stop_loss, equity=equity,
                    available_capital=available_buying_power,
                    risk_per_trade_usd=risk_per_trade_usd,
                    position_size_pct=dynamic_size_pct, min_notional=min_notional)
                notional_usd = sizing.get("notional_usd", 0)
                if notional_usd <= 0:
                    rejected_trades.append({**c, "reason": sizing.get("reason", "Zero notional")}); continue
            else:
                notional_usd = equity * (dynamic_size_pct / 100)
                if notional_usd < min_notional:
                    rejected_trades.append({**c, "reason": "Below min notional"}); continue

            if metals_enabled and ticker in ("GLD", "SLV"):
                approved_metals = sum(float(t.get("notional_usd") or 0) for t in approved_trades if t.get("ticker") in ("GLD", "SLV"))
                room = max(0.0, equity * (max_metals_pct / 100.0) - metals_mv - approved_metals)
                if room < min_notional:
                    rejected_trades.append({**c, "reason": f"Metals sleeve full (max {max_metals_pct}%)"}); continue
                if notional_usd > room:
                    notional_usd = round(room, 2)

            used = sum(float(t.get("notional_usd") or 0) for t in approved_trades)
            remaining = max(0.0, available_buying_power - used)
            if notional_usd > remaining:
                if remaining < min_notional:
                    rejected_trades.append({**c, "reason": "Insufficient cash"}); continue
                notional_usd = round(remaining, 2)

            if channel == "SHORT":
                short_max_pct = float(params.get("short_max_pct", 5.0))
                short_mv = sum(abs(float(p.get("market_value") or 0)) for p in positions if float(p.get("qty") or 0) < 0)
                short_room = max(0.0, equity * (short_max_pct / 100.0) - short_mv)
                notional_usd = min(notional_usd, short_room)
            approved_trades.append({
                **c, "notional_usd": round(notional_usd, 2), "sizing_mode": "notional",
                "approved": True, "sector": sector,
                "pct_of_equity": round(notional_usd / equity * 100, 2), "dps": dps, "kelly": kelly,
            })
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

        try:
            await build_max_risk_shadow(context, account, positions, market_ctx, params, loss_check)
        except Exception as e:
            print(f"  max risk shadow error: {e}")

        return {
            "approved_trades": approved_trades,
            "rejected_trades": rejected_trades,
            "approved_sells": sell_signals,
            "risk_report": {
                "equity": round(equity, 2), "cash": round(cash, 2),
                "metals_mv": round(metals_mv, 2), "max_metals_pct": max_metals_pct,
                "loss_check": loss_check, "final_multiplier": round(final_multiplier, 3),
                "kelly": kelly,
                "max_live": {"enabled": max_live_enabled, "slots": max_live_slots, "open": open_max_positions},
                "trend_live": {"enabled": trend_live_enabled, "slots": trend_live_slots, "open": open_trend_positions},
                "mode": "restored_dps_kelly_shadow_metals",
            },
        }

    async def learn(self) -> dict:
        return {"status": "ok", "message": "risk learn: using stored params / history"}
