"""Tests for core.models — Signal, Trade, AccountState."""
from __future__ import annotations

import pytest

from core.models import AccountState, Side, Signal, SignalStrength, Trade, TradeStatus
from tests.conftest import make_signal, make_trade


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------

class TestSignal:
    def test_long_risk_distance(self):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110)
        assert sig.risk_distance == pytest.approx(5.0)

    def test_short_risk_distance(self):
        sig = make_signal(side=Side.SHORT, entry=100, sl=105, tp=90)
        assert sig.risk_distance == pytest.approx(5.0)

    def test_long_reward_distance(self):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110)
        assert sig.reward_distance == pytest.approx(10.0)

    def test_short_reward_distance(self):
        sig = make_signal(side=Side.SHORT, entry=100, sl=105, tp=90)
        assert sig.reward_distance == pytest.approx(10.0)

    def test_rr_ratio(self):
        sig = make_signal(entry=100, sl=95, tp=110)
        assert sig.rr_ratio == pytest.approx(2.0)

    def test_rr_ratio_zero_risk(self):
        sig = make_signal(entry=100, sl=100, tp=110)
        assert sig.rr_ratio == 0.0

    def test_default_timestamp_is_utc(self):
        sig = make_signal()
        assert sig.timestamp.tzinfo is not None


# ---------------------------------------------------------------------------
# Trade
# ---------------------------------------------------------------------------

class TestTrade:
    def test_is_open(self):
        trade = make_trade(status=TradeStatus.OPEN)
        assert trade.is_open is True

    def test_is_not_open_when_pending(self):
        trade = make_trade(status=TradeStatus.PENDING)
        assert trade.is_open is False

    def test_update_pnl_long_profit(self):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110)
        trade = make_trade(signal=sig, quantity=2.0, notional=200.0)
        trade.open_price = 100.0
        trade.remaining_quantity = 2.0
        trade.remaining_notional = 200.0

        trade.update_pnl(105.0)
        assert trade.pnl == pytest.approx(10.0)
        assert trade.pnl_pct == pytest.approx(5.0)

    def test_update_pnl_short_profit(self):
        sig = make_signal(side=Side.SHORT, entry=100, sl=105, tp=90)
        trade = make_trade(signal=sig, quantity=2.0, notional=200.0)
        trade.open_price = 100.0
        trade.remaining_quantity = 2.0
        trade.remaining_notional = 200.0

        trade.update_pnl(95.0)
        assert trade.pnl == pytest.approx(10.0)

    def test_update_pnl_long_loss(self):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110)
        trade = make_trade(signal=sig, quantity=2.0, notional=200.0)
        trade.open_price = 100.0
        trade.remaining_quantity = 2.0
        trade.remaining_notional = 200.0

        trade.update_pnl(97.0)
        assert trade.pnl == pytest.approx(-6.0)

    def test_update_pnl_no_open_price(self):
        trade = make_trade()
        trade.update_pnl(105.0)
        assert trade.pnl == 0.0

    def test_update_pnl_after_partial_tp(self):
        """After TP1 closes half, PnL includes realized + unrealized."""
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110)
        trade = make_trade(signal=sig, quantity=2.0, notional=200.0)
        trade.open_price = 100.0
        trade.remaining_quantity = 1.0
        trade.remaining_notional = 100.0
        trade.realized_pnl = 5.0  # banked from TP1

        trade.update_pnl(105.0)
        # total pnl = realized (5) + unrealized (5*1 = 5) = 10
        assert trade.pnl == pytest.approx(10.0)
        # pnl_pct based on initial notional: 10/200 = 5%
        assert trade.pnl_pct == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# AccountState
# ---------------------------------------------------------------------------

class TestAccountState:
    def test_snapshot_fields(self):
        acc = AccountState(
            equity=1000, free_margin=700, used_margin=300,
            open_trades=2, daily_pnl=10, daily_pnl_pct=1.0,
            total_pnl=50, consecutive_losses=0, win_rate=0.6,
        )
        assert acc.equity == 1000
        assert acc.win_rate == 0.6
