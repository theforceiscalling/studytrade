"""Unit tests for Telegram notification helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from studytrade.notifications.telegram import (
    is_telegram_configured,
    notify_signal_detected,
    notify_trade_closed,
    notify_trade_opened,
    send_telegram_message,
)


def test_is_telegram_configured(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert is_telegram_configured() is False

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")
    assert is_telegram_configured() is True


def test_send_telegram_message_success_and_failure(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")

    ok_resp = MagicMock(status_code=200)
    with patch("studytrade.notifications.telegram.requests.post", return_value=ok_resp) as mock_post:
        assert send_telegram_message("hello") is True
        mock_post.assert_called_once()
        assert "bot123:ABC/sendMessage" in mock_post.call_args.args[0]
        assert mock_post.call_args.kwargs["json"]["chat_id"] == "999999"

    err_resp = MagicMock(status_code=401, text="Unauthorized")
    with patch("studytrade.notifications.telegram.requests.post", return_value=err_resp):
        assert send_telegram_message("hello") is False

    with patch("studytrade.notifications.telegram.requests.post", side_effect=RuntimeError("timeout")):
        assert send_telegram_message("hello") is False


def test_notify_helpers_format_messages(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")

    ok_resp = MagicMock(status_code=200)
    with patch("studytrade.notifications.telegram.requests.post", return_value=ok_resp) as mock_post:
        assert notify_signal_detected({
            "underlying": "NIFTY",
            "direction": "BUY_PUT",
            "confidence_pct": 92.5,
            "contract": "NIFTY08DEC25800PE",
            "expiry": "2026-12-08",
            "spot": 25893.2,
            "entry_price": 120.0,
            "target_price": 192.0,
            "stop_loss_price": 84.0,
            "capital_required": 3000.0,
            "reason": "Score 92.5/100 <test>",
        }) is True
        assert "&lt;test&gt;" in mock_post.call_args.kwargs["json"]["text"]

        assert notify_trade_opened({
            "symbol": "NIFTY08DEC25800PE",
            "entry_price": 120.0,
            "target_price": 192.0,
            "stop_loss_price": 84.0,
            "n_lots": 1,
            "confidence": 92.5,
        }) is True

        assert notify_trade_closed({
            "symbol": "NIFTY08DEC25800PE",
            "exit_reason": "PROFIT_TARGET",
            "entry_price": 120.0,
            "exit_price": 192.0,
            "realized_pnl": 1800.0,
        }) is True
