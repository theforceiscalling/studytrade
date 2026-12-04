"""
StudyTrade — Autonomous Auto-Execution and Auto-Square-Off Engine
================================================================

Autonomous execution system for forward paper-trading:
- Auto-buys high-conviction Gamma Squeeze & Dealer Cascade signals within ₹20,000 risk limits.
- Continuously monitors open positions against hard Stop-Loss (e.g. -30%), asymmetric
  Profit Target (e.g. +50%), DTE expiration cutoffs, and intraday 15:20 IST auto-squareoff rules.
- Fully integrated with SQLite ledger (`data/paper_journal.db`) and statutory transaction cost engine.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from studytrade.constants import INSTRUMENTS, OptionType
from studytrade.live.session_engine import get_live_tick_cache
from studytrade.math.bsm import bsm_price
from studytrade.paper.journal import PaperJournal

logger = logging.getLogger("studytrade.auto_trader")
_CYCLE_LOCK = threading.Lock()

CONFIG_PATH = Path("data/auto_trader_config.json")

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "auto_buy": True,
    "auto_squareoff": True,
    "profit_target_pct": 50.0,
    "stop_loss_pct": 25.0,
    "target_delta": 0.35,
    "min_confidence_pct": 70.0,
    "max_capital_per_trade": 5000.0,
    "total_capital_limit": 20000.0,
    "max_open_positions": 3,
    "auto_squareoff_time_ist": "15:20",
}


class AutoTrader:
    """
    Coordinates automatic execution and rules-based auto-square-off.
    """

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / "auto_trader_config.json"
        self.journal = PaperJournal(self.data_dir / "paper_journal.db")
        self.tick_cache = get_live_tick_cache()
        self.config = self.load_config()

    def load_config(self) -> dict[str, Any]:
        """Load configuration from JSON or initialize defaults."""
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    merged = DEFAULT_CONFIG.copy()
                    merged.update(cfg)
                    return merged
            except Exception as e:
                logger.warning("Could not read auto trader config: %s", e)
        return DEFAULT_CONFIG.copy()

    def save_config(self, new_config: dict[str, Any]) -> dict[str, Any]:
        """Update and persist configuration."""
        self.config.update(new_config)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)
        return self.config

    def toggle_master(self) -> bool:
        """Toggle master enabled state."""
        self.config["enabled"] = not self.config.get("enabled", True)
        self.save_config(self.config)
        return bool(self.config["enabled"])

    def evaluate_and_auto_square_off(self) -> list[dict[str, Any]]:
        """
        Check all open positions against Profit Target, Stop Loss, DTE expiry,
        and intraday time stops. Squares off any triggering position automatically.
        """
        if not self.config.get("enabled", True) or not self.config.get("auto_squareoff", True):
            return []

        open_positions = self.journal.get_open_positions()
        if not open_positions:
            return []

        now = datetime.now()
        cur_time = now.time()
        sq_hour, sq_min = [int(x) for x in self.config.get("auto_squareoff_time_ist", "15:20").split(":")]
        sq_time_limit = dtime(sq_hour, sq_min)

        target_pct = float(self.config.get("profit_target_pct", 50.0))
        sl_pct = float(self.config.get("stop_loss_pct", 30.0))

        closed_trades: list[dict[str, Any]] = []

        for pos in open_positions:
            sym = pos["symbol"]
            entry_price = float(pos.get("entry_price", 0.0))
            if entry_price <= 0.0:
                continue

            # Skip instant exit evaluation within 60s of entry (prevents stale/crossed-tick whipsaw)
            entry_time_raw = pos.get("entry_time")
            if entry_time_raw:
                try:
                    entry_dt = pd.to_datetime(entry_time_raw).to_pydatetime()
                    if entry_dt.tzinfo is not None:
                        entry_dt = entry_dt.replace(tzinfo=None)
                    if 0 <= (now - entry_dt).total_seconds() < 60:
                        continue
                except Exception:
                    pass

            target_price = float(pos.get("target_price") or (entry_price * (1.0 + target_pct / 100.0)))
            stop_loss_price = float(pos.get("stop_loss_price") or (entry_price * (1.0 - sl_pct / 100.0)))

            # 1. Determine Current Market Price (Bid/LTP)
            current_price = entry_price
            db_price = float(pos.get("current_price", 0.0))
            tick = self.tick_cache.get_tick(sym)
            if tick and "last_price" in tick and tick.get("is_fresh", False):
                ltp_v = float(tick.get("last_price") or 0.0)
                bid_v = float(tick.get("bid") or 0.0)
                current_price = ltp_v if ltp_v > 0.0 else (bid_v if bid_v > 0.0 else entry_price)
                self.journal.update_current_price(sym, current_price)
            elif db_price > 0.0 and abs(db_price - entry_price) > 1e-4:
                current_price = db_price
            elif tick and "last_price" in tick:
                ltp_v = float(tick.get("last_price") or 0.0)
                bid_v = float(tick.get("bid") or 0.0)
                current_price = ltp_v if ltp_v > 0.0 else (bid_v if bid_v > 0.0 else entry_price)
            else:
                current_price = entry_price

            pnl_pct = ((current_price - entry_price) / entry_price) * 100.0

            # 2. Check Expiry and Time Stops
            exp_date = None
            if "expiry" in pos and pos["expiry"]:
                try:
                    exp_date = pd.to_datetime(pos["expiry"]).date()
                except Exception:
                    pass

            is_expired = False
            is_intraday_cutoff = False
            if exp_date:
                today = now.date()
                if today > exp_date:
                    is_expired = True
                elif today == exp_date and cur_time >= sq_time_limit:
                    is_intraday_cutoff = True

            should_close = False
            exit_reason = "MANUAL_SQUARE_OFF"

            # 3. Evaluate Exit Conditions
            if current_price >= target_price or pnl_pct >= target_pct:
                should_close = True
                exit_reason = f"PROFIT_TARGET_HIT (+{pnl_pct:.1f}%)"
            elif current_price <= stop_loss_price or pnl_pct <= -sl_pct:
                should_close = True
                exit_reason = f"STOP_LOSS_HIT ({pnl_pct:.1f}%)"
            elif is_expired:
                should_close = True
                exit_reason = "EXPIRY_SETTLEMENT"
            elif is_intraday_cutoff:
                should_close = True
                exit_reason = "INTRADAY_AUTO_SQUAREOFF"

            if should_close:
                res = self.journal.close_position(
                    position_id=pos.get("id"),
                    symbol=sym,
                    exit_price=current_price,
                    exit_time=now,
                    exit_reason=exit_reason,
                )
                if res:
                    logger.info("Auto-Squared Off %s: %s | Net PnL: ₹%s", sym, exit_reason, res.get("net_pnl"))
                    closed_trades.append(res)

        return closed_trades

    def evaluate_and_auto_buy(self) -> list[dict[str, Any]]:
        """
        Record every new calibrated signal and, when limits allow, paper-buy it.

        A signal (underlying + data date + direction) is handled once; later cycles skip it,
        so a closed position is never re-opened by the same signal.
        """
        auto_buy_on = bool(self.config.get("enabled", True) and self.config.get("auto_buy", True))

        open_positions = self.journal.get_open_positions()
        max_pos = int(self.config.get("max_open_positions", 3))

        total_cap_limit = float(self.config.get("total_capital_limit", 20000.0))
        max_trade_cap = float(self.config.get("max_capital_per_trade", 5000.0))
        deployed_capital = sum(
            float(p.get("entry_price", 0.0)) * int(p.get("lot_size", 25)) * int(p.get("n_lots", 1))
            for p in open_positions
        )
        available_capital = max(0.0, total_cap_limit - deployed_capital)

        existing_underlyings = {p.get("underlying_symbol", "") for p in open_positions}
        existing_symbols = {p.get("symbol", "") for p in open_positions}

        min_conf = float(self.config.get("min_confidence_pct", 60.0))
        target_delta = float(self.config.get("target_delta", 0.35))
        tp_pct = float(self.config.get("profit_target_pct", 50.0))
        sl_pct = float(self.config.get("stop_loss_pct", 30.0))
        params = {
            "target_delta": target_delta,
            "profit_target_pct": tp_pct,
            "stop_loss_pct": sl_pct,
            "min_confidence_pct": min_conf,
        }

        opened_trades: list[dict[str, Any]] = []

        from studytrade.data.store import DataStore
        from studytrade.notifications.telegram import notify_signal_detected, notify_trade_opened
        from studytrade.paper.signal_log import SignalLog
        from studytrade.strategy.signals.gamma_squeeze import GammaSqueezeStrategy

        try:
            from dashboard.views import _get_manual_trade_recommendation
        except ImportError:
            from web.dashboard.views import _get_manual_trade_recommendation

        store = DataStore(self.data_dir)
        signal_log = SignalLog(self.journal.db_path)

        from studytrade.data.fetchers.nse_delayed import _is_nse_market_open_ist

        target_symbols = list(INSTRUMENTS.keys()) if _is_nse_market_open_ist() else ["CRUDEOILM", "NATURALGAS"]
        for sym in target_symbols:
            try:
                spot_df = store.load_spot(sym)
                opt_df = store.load_options(sym)
                if spot_df.empty or opt_df.empty:
                    continue

                latest_ts = opt_df["timestamp"].max()
                opt_slice = opt_df[opt_df["timestamp"] == latest_ts]
                if "expiry" in opt_slice.columns and not opt_slice.empty:
                    front_exp = opt_slice["expiry"].min()
                    opt_slice = opt_slice[opt_slice["expiry"] == front_exp]
                spot_slice = spot_df.tail(10)
                spot_close = float(spot_df["close"].iloc[-1])
                data_date = pd.to_datetime(latest_ts).strftime("%Y-%m-%d")

                if sym in ("CRUDEOILM", "NATURALGAS"):
                    from studytrade.data.fetchers.mcx_delayed import overlay_live_mcx_on_chain
                    spot_close, opt_slice = overlay_live_mcx_on_chain(sym, spot_close, opt_slice, cache_only=True)
                else:
                    from studytrade.data.fetchers.nse_delayed import overlay_live_nse_on_chain
                    spot_close, opt_slice = overlay_live_nse_on_chain(sym, spot_close, opt_slice, cache_only=True)
                if not spot_slice.empty and spot_close > 0:
                    spot_slice = spot_slice.copy()
                    spot_slice.loc[spot_slice.index[-1], "close"] = spot_close

                strat = GammaSqueezeStrategy(
                    target_delta=target_delta,
                    squeeze_score_threshold=min_conf,
                    allow_bearish=True,
                )
                raw_sigs = strat.generate_signals(spot_slice, opt_slice)

                for sig in raw_sigs:
                    direction = sig.direction.value
                    rec = _get_manual_trade_recommendation(
                        opt_slice,
                        direction,
                        spot_close,
                        target_delta=sig.target_delta,
                        profit_target_pct=tp_pct,
                        stop_loss_pct=sl_pct,
                        symbol=sym,
                    ) or {}
                    c_sym = rec.get("contract_symbol", "")
                    entry_price = float(rec.get("ask", rec.get("premium", 0.0)) or 0.0)
                    lot_size = int(rec.get("lot_size", 25))
                    req_cap = float(rec.get("capital_per_lot", entry_price * lot_size))
                    expiry = str(opt_slice["expiry"].iloc[0])[:10] if "expiry" in opt_slice.columns else ""

                    sig_payload = {
                        "signal_key": signal_log.make_key(sym, data_date, direction),
                        "data_date": data_date,
                        "underlying": sym,
                        "direction": direction,
                        "confidence_pct": round(sig.strength * 100, 1),
                        "spot": spot_close,
                        "contract": c_sym,
                        "strike": rec.get("strike"),
                        "expiry": expiry,
                        "entry_price": entry_price,
                        "target_price": rec.get("target_price"),
                        "stop_loss_price": rec.get("stop_loss_price"),
                        "lot_size": lot_size,
                        "capital_required": req_cap,
                        "reason": sig.reason,
                        "params_json": params,
                    }
                    signal_id = signal_log.record_if_new(sig_payload)
                    if signal_id is None:
                        continue  # already seen and handled in an earlier cycle

                    notify_signal_detected({
                        **sig_payload,
                        "generated_at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M:%S IST"),
                    })

                    skip = None
                    if not auto_buy_on:
                        skip = ("LOGGED_AUTO_BUY_OFF", "Auto-buy disabled")
                    elif not c_sym or entry_price <= 0:
                        skip = ("SKIPPED_NO_CONTRACT", "No tradable contract found")
                    elif len(open_positions) + len(opened_trades) >= max_pos:
                        skip = ("SKIPPED_MAX_POSITIONS", f"Max open positions ({max_pos}) reached")
                    elif sym in existing_underlyings:
                        skip = ("SKIPPED_POSITION_OPEN", f"{sym} already has an open position")
                    elif c_sym in existing_symbols:
                        skip = ("SKIPPED_DUPLICATE_CONTRACT", "Contract already held")
                    elif req_cap > max_trade_cap or req_cap > available_capital:
                        skip = (
                            "SKIPPED_CAPITAL_LIMIT",
                            f"Needs ₹{req_cap:.0f}; per-trade cap ₹{max_trade_cap:.0f}, available ₹{available_capital:.0f}",
                        )
                    if skip:
                        signal_log.set_action(signal_id, skip[0], skip[1])
                        continue

                    target_price = float(rec.get("target_price", round(entry_price * (1 + tp_pct / 100.0), 2)))
                    stop_loss_price = float(rec.get("stop_loss_price", round(entry_price * (1 - sl_pct / 100.0), 2)))

                    pos_id = self.journal.add_open_position(
                        symbol=c_sym,
                        underlying_symbol=sym,
                        strike=float(rec.get("strike", 0.0)),
                        expiry=expiry,
                        option_type="CE" if "CALL" in direction else "PE",
                        n_lots=1,
                        lot_size=lot_size,
                        entry_price=entry_price,
                        current_price=entry_price,
                        entry_iv=16.0,
                        strategy="Auto-Trader (Gamma Squeeze)",
                        target_price=target_price,
                        stop_loss_price=stop_loss_price,
                    )
                    entry_time = next(
                        (p["entry_time"] for p in self.journal.get_open_positions() if p["id"] == pos_id), None
                    )
                    signal_log.set_action(signal_id, "EXECUTED", "Paper position opened", pos_id, entry_time)

                    trade_info = {
                        "id": pos_id,
                        "symbol": c_sym,
                        "underlying_symbol": sym,
                        "entry_price": entry_price,
                        "target_price": target_price,
                        "stop_loss_price": stop_loss_price,
                        "lot_size": lot_size,
                        "confidence": round(sig.strength * 100, 1),
                        "capital_deployed": req_cap,
                    }
                    opened_trades.append(trade_info)
                    notify_trade_opened(trade_info)
                    available_capital -= req_cap
                    existing_underlyings.add(sym)
                    existing_symbols.add(c_sym)

                    logger.info(
                        "Auto-Trader Executed Buy: %s @ ₹%s | TP: ₹%s | SL: ₹%s",
                        c_sym, entry_price, target_price, stop_loss_price,
                    )
            except Exception as e:
                logger.error("Error in auto-buy for %s: %s", sym, e)

        return opened_trades

    def run_cycle(self) -> dict[str, Any]:
        """Run one autonomous cycle; serialised across threads and processes."""
        import os
        import time

        lock_path = self.data_dir / ".auto_trader.lock"
        with _CYCLE_LOCK:
            try:
                if lock_path.exists() and (time.time() - lock_path.stat().st_mtime) > 300:
                    lock_path.unlink(missing_ok=True)
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
            except OSError:
                return {"opened_trades": [], "closed_trades": [], "skipped": "locked"}
            try:
                return self._run_cycle_unlocked()
            finally:
                lock_path.unlink(missing_ok=True)

    def _run_cycle_unlocked(self) -> dict[str, Any]:
        """
        Execute one complete autonomous cycle:
        1. Sync delayed quotes from official NSE option chain.
        2. Evaluate exits and auto-square-off hit positions.
        3. Evaluate entries and auto-buy eligible signals.
        """
        try:
            from studytrade.data.fetchers.nse_delayed import get_nse_delayed_fetcher
            get_nse_delayed_fetcher().sync_to_tick_cache(journal=self.journal)
        except Exception as e:
            logger.warning("NSE delayed sync error in run_cycle: %s", e)

        closed = self.evaluate_and_auto_square_off()
        for c in closed:
            try:
                from studytrade.notifications.telegram import notify_trade_closed
                notify_trade_closed(c)
            except Exception:
                pass
        opened = self.evaluate_and_auto_buy()

        open_positions = self.journal.get_open_positions()
        deployed = sum(
            float(p.get("entry_price", 0.0)) * int(p.get("lot_size", 25)) * int(p.get("n_lots", 1))
            for p in open_positions
        )
        total_limit = float(self.config.get("total_capital_limit", 20000.0))

        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "RUNNING" if self.config.get("enabled", True) else "PAUSED",
            "closed_trades": closed,
            "opened_trades": opened,
            "open_positions_count": len(open_positions),
            "deployed_capital": round(deployed, 2),
            "available_capital": round(max(0.0, total_limit - deployed), 2),
            "config": self.config,
        }


_auto_trader_instance: AutoTrader | None = None


def get_auto_trader(data_dir: str | Path = "data") -> AutoTrader:
    """Singleton getter for AutoTrader."""
    global _auto_trader_instance
    if _auto_trader_instance is None:
        _auto_trader_instance = AutoTrader(data_dir=data_dir)
    return _auto_trader_instance
