"""Tests for utils.notifier — event dispatcher."""
from __future__ import annotations

import pytest

from core.models import Side, SignalStrength
from core.scoring import ScoreResult
from utils.notifier import Notifier
from tests.conftest import make_signal, make_trade


def _make_score_result(signal=None) -> ScoreResult:
    sig = signal or make_signal()
    return ScoreResult(
        symbol=sig.symbol,
        side=sig.side,
        total_score=70,
        best_signal=sig,
        contributing_strategies=[sig.strategy],
        strategy_count=1,
    )


@pytest.fixture()
def notifier() -> Notifier:
    return Notifier()


class TestSignalListeners:
    def test_callback_invoked(self, notifier):
        received = []
        notifier.on_signal(lambda t, sr, cp: received.append(t))

        trade = make_trade()
        sr = _make_score_result(trade.signal)
        notifier.signal_accepted(trade, sr, "")
        assert len(received) == 1
        assert received[0] is trade

    def test_multiple_listeners(self, notifier):
        a, b = [], []
        notifier.on_signal(lambda t, sr, cp: a.append(t))
        notifier.on_signal(lambda t, sr, cp: b.append(t))

        trade = make_trade()
        sr = _make_score_result(trade.signal)
        notifier.signal_accepted(trade, sr, "")
        assert len(a) == 1
        assert len(b) == 1

    def test_listener_failure_isolated(self, notifier):
        """One failing listener should not block others."""
        received = []

        def failing(t, sr, cp):
            raise RuntimeError("boom")

        notifier.on_signal(failing)
        notifier.on_signal(lambda t, sr, cp: received.append(t))

        trade = make_trade()
        sr = _make_score_result(trade.signal)
        notifier.signal_accepted(trade, sr, "")
        assert len(received) == 1  # Second listener still ran


class TestTpHitListeners:
    def test_tp_hit_callback(self, notifier):
        received = []
        notifier.on_tp_hit(lambda t, lvl: received.append((t, lvl)))

        trade = make_trade()
        notifier.tp_hit(trade, 1)
        assert len(received) == 1
        assert received[0][1] == 1

    def test_tp_hit_failure_isolated(self, notifier):
        received = []

        def failing(t, lvl):
            raise RuntimeError("fail")

        notifier.on_tp_hit(failing)
        notifier.on_tp_hit(lambda t, lvl: received.append(lvl))

        notifier.tp_hit(make_trade(), 2)
        assert received == [2]


class TestTradeClosedListeners:
    def test_trade_closed_callback(self, notifier):
        received = []
        notifier.on_trade_closed(lambda t, cp: received.append(t))

        trade = make_trade()
        notifier.trade_closed(trade, "")
        assert len(received) == 1

    def test_trade_closed_failure_isolated(self, notifier):
        received = []

        def failing(t, cp):
            raise ValueError("crash")

        notifier.on_trade_closed(failing)
        notifier.on_trade_closed(lambda t, cp: received.append(t))

        notifier.trade_closed(make_trade(), "")
        assert len(received) == 1


class TestNoListeners:
    def test_no_error_without_listeners(self, notifier):
        """Dispatching with no listeners should be a no-op."""
        trade = make_trade()
        sr = _make_score_result(trade.signal)
        notifier.signal_accepted(trade, sr, "")
        notifier.tp_hit(make_trade(), 1)
        notifier.trade_closed(make_trade(), "")
