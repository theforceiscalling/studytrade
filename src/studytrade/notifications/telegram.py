"""
Telegram Bot notification client for StudyTrade.

Reads ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` from environment variables
(or ``.env`` via python-dotenv) and sends instant alerts when live signals are
detected or paper trades are opened/closed.
"""

from __future__ import annotations

import html
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("studytrade.telegram")
IST = timezone(timedelta(hours=5, minutes=30))

TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}/sendMessage"


def _get_credentials() -> tuple[str, str]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return token, chat_id


def is_telegram_configured() -> bool:
    """Return True when both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""
    token, chat_id = _get_credentials()
    return bool(token and chat_id)


def send_telegram_message(text: str, parse_mode: str = "HTML") -> bool:
    """Send a message to the configured Telegram chat. Never raises on failure."""
    token, chat_id = _get_credentials()
    if not token or not chat_id:
        return False

    try:
        resp = requests.post(
            TELEGRAM_API_BASE.format(token=token),
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            },
            timeout=8,
        )
        if resp.status_code != 200:
            logger.warning("Telegram API returned %s: %s", resp.status_code, resp.text[:200])
            return False
        return True
    except Exception as exc:
        logger.warning("Failed sending Telegram message: %s", exc)
        return False


def notify_signal_detected(signal: dict[str, Any]) -> bool:
    """Send an instant alert when a new high-confidence Gamma Squeeze signal is detected."""
    sym = html.escape(str(signal.get("underlying", "")))
    direction = html.escape(str(signal.get("direction", "")))
    conf = float(signal.get("confidence_pct", 0.0) or 0.0)
    contract = html.escape(str(signal.get("contract") or "N/A"))
    expiry = html.escape(str(signal.get("expiry") or ""))
    spot = float(signal.get("spot", 0.0) or 0.0)
    entry = float(signal.get("entry_price", 0.0) or 0.0)
    target = float(signal.get("target_price") or 0.0)
    stop_loss = float(signal.get("stop_loss_price") or 0.0)
    cap = float(signal.get("capital_required", 0.0) or 0.0)
    reason = html.escape(str(signal.get("reason") or ""))
    generated_at = html.escape(
        str(signal.get("generated_at") or signal.get("detected_at") or datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"))
    )

    text = (
        f"<b>StudyTrade Signal Detected</b>\n"
        f"<b>{sym}</b> — <code>{direction}</code> ({conf:.1f}%)\n"
        f"Generated: <code>{generated_at}</code>\n"
        f"Contract: <code>{contract}</code> (Exp: {expiry})\n"
        f"Spot: ₹{spot:,.2f} | Entry/LTP: ₹{entry:,.2f}\n"
        f"Target: ₹{target:,.2f} | Stop Loss: ₹{stop_loss:,.2f}\n"
        f"Capital/Lot: ₹{cap:,.2f}\n"
        f"<i>{reason}</i>"
    )
    return send_telegram_message(text)


def notify_trade_opened(trade: dict[str, Any]) -> bool:
    """Send an instant alert when AutoTrader opens a paper trade."""
    sym = html.escape(str(trade.get("symbol", "")))
    entry = float(trade.get("entry_price", 0.0) or 0.0)
    target = float(trade.get("target_price", 0.0) or 0.0)
    stop_loss = float(trade.get("stop_loss_price", 0.0) or 0.0)
    lots = int(trade.get("n_lots", 1) or 1)
    conf = float(trade.get("confidence", 0.0) or 0.0)

    text = (
        f"<b>Paper Trade Opened</b>\n"
        f"Contract: <code>{sym}</code> ({lots} lot)\n"
        f"Entry: ₹{entry:,.2f} | Conf: {conf:.1f}%\n"
        f"Target: ₹{target:,.2f} | Stop Loss: ₹{stop_loss:,.2f}"
    )
    return send_telegram_message(text)


def notify_trade_closed(trade: dict[str, Any]) -> bool:
    """Send an instant alert when AutoTrader closes/squares off a paper trade."""
    sym = html.escape(str(trade.get("symbol", "")))
    reason = html.escape(str(trade.get("exit_reason", "")))
    entry = float(trade.get("entry_price", 0.0) or 0.0)
    exit_p = float(trade.get("exit_price", 0.0) or 0.0)
    pnl = float(trade.get("realized_pnl", 0.0) or 0.0)
    sign = "+" if pnl >= 0 else ""

    text = (
        f"<b>Paper Trade Closed ({reason})</b>\n"
        f"Contract: <code>{sym}</code>\n"
        f"Entry: ₹{entry:,.2f} → Exit: ₹{exit_p:,.2f}\n"
        f"Realized P&amp;L: <b>{sign}₹{pnl:,.2f}</b>"
    )
    return send_telegram_message(text)
