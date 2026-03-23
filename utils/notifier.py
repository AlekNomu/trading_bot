"""
Lightweight notification dispatcher.

The engine registers listener callbacks at startup (e.g. Discord, Telegram).
During the cycle it calls ``signal_accepted()`` / ``trade_closed()`` without
knowing which channels are wired.  Failures in one listener never affect
others or the trading cycle.
"""
from __future__ import annotations

from typing import Callable, List

from core.models import Trade
from core.scoring import ScoreResult
from utils.logger import get_logger

logger = get_logger(__name__)

SignalListener = Callable[[Trade, ScoreResult, str], None]
TradeListener = Callable[[Trade, str], None]
TpListener = Callable[[Trade, int], None]


class Notifier:
    """Fan-out dispatcher for trade lifecycle events."""

    def __init__(self) -> None:
        self._on_signal: List[SignalListener] = []
        self._on_tp_hit: List[TpListener] = []
        self._on_trade_closed: List[TradeListener] = []

    def on_signal(self, callback: SignalListener) -> None:
        """Register a callback invoked when a signal is accepted."""
        self._on_signal.append(callback)

    def on_tp_hit(self, callback: TpListener) -> None:
        """Register a callback invoked when a take-profit level is hit."""
        self._on_tp_hit.append(callback)

    def on_trade_closed(self, callback: TradeListener) -> None:
        """Register a callback invoked when a trade is closed."""
        self._on_trade_closed.append(callback)

    def signal_accepted(self, trade: Trade, score_result: ScoreResult, chart_path: str = "") -> None:
        for cb in self._on_signal:
            try:
                cb(trade, score_result, chart_path)
            except Exception as exc:
                logger.warning("Notification listener failed on signal: %s", exc)

    def tp_hit(self, trade: Trade, level: int) -> None:
        for cb in self._on_tp_hit:
            try:
                cb(trade, level)
            except Exception as exc:
                logger.warning("Notification listener failed on TP hit: %s", exc)

    def trade_closed(self, trade: Trade, chart_path: str = "") -> None:
        for cb in self._on_trade_closed:
            try:
                cb(trade, chart_path)
            except Exception as exc:
                logger.warning("Notification listener failed on trade close: %s", exc)
