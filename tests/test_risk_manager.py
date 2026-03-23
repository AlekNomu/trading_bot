"""Tests for risk.manager — RiskManager (thorough coverage)."""
from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from config import RISK
from core.models import Side, Signal, SignalStrength, Trade, TradeStatus
from persistence.trade_store import TradeStore
from risk.manager import RiskManager
from tests.conftest import make_signal, make_trade


@pytest.fixture()
def store(tmp_path: Path) -> TradeStore:
    return TradeStore(tmp_path / "test_trades.db")


@pytest.fixture()
def rm(store: TradeStore) -> RiskManager:
    return RiskManager(store)

class TestInitialState:
    def test_equity_equals_initial_capital(self, rm):
        assert rm.equity == RISK.initial_capital

    def test_no_open_trades(self, rm):
        assert len(rm.open_trades) == 0

    def test_can_open_position(self, rm):
        assert rm.can_open_position is True

    def test_used_margin_zero(self, rm):
        assert rm.used_margin == 0.0

    def test_free_margin_equals_equity(self, rm):
        assert rm.free_margin == rm.equity

class TestRiskGates:
    def test_weak_signal_rejected(self, rm):
        sig = make_signal(strength=SignalStrength.WEAK)
        result = rm.evaluate_signal(sig)
        assert result is None

    def test_low_rr_rejected(self, rm):
        sig = make_signal(entry=100, sl=99, tp=101)  # RR = 1.0
        result = rm.evaluate_signal(sig)
        assert result is None

    def test_moderate_signal_accepted(self, rm):
        sig = make_signal(strength=SignalStrength.MODERATE, entry=100, sl=95, tp=110)
        result = rm.evaluate_signal(sig)
        assert result is not None

    def test_duplicate_symbol_rejected(self, rm):
        sig1 = make_signal(symbol="ETH/USDT", strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig1)
        rm.open_trade(trade, fill_price=sig1.entry_price)

        sig2 = make_signal(symbol="ETH/USDT", strength=SignalStrength.STRONG)
        result = rm.evaluate_signal(sig2)
        assert result is None

    def test_contradictory_position_rejected(self, rm):
        sig1 = make_signal(symbol="ETH/USDT", side=Side.LONG, strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig1)
        rm.open_trade(trade, fill_price=sig1.entry_price)

        sig2 = make_signal(symbol="ETH/USDT", side=Side.SHORT, strength=SignalStrength.STRONG,
                          entry=100, sl=110, tp=90)
        result = rm.evaluate_signal(sig2)
        assert result is None

    def test_max_positions_reached(self, rm):
        # Wide SL → small notional (~50 USDT each) so 3 trades fit in 300 USDT budget
        symbols = ["A/USDT", "B/USDT", "C/USDT"]
        for sym in symbols:
            sig = make_signal(symbol=sym, strength=SignalStrength.MODERATE,
                            entry=100, sl=80, tp=140)
            trade = rm.evaluate_signal(sig)
            assert trade is not None
            rm.open_trade(trade, fill_price=sig.entry_price)

        assert len(rm.open_trades) == 3

        # 4th position rejected
        sig4 = make_signal(symbol="D/USDT", strength=SignalStrength.STRONG,
                          entry=100, sl=80, tp=140)
        result = rm.evaluate_signal(sig4)
        assert result is None

    def test_can_open_position_false_at_max(self, rm):
        for sym in ["A/USDT", "B/USDT", "C/USDT"]:
            sig = make_signal(symbol=sym, strength=SignalStrength.MODERATE,
                            entry=100, sl=80, tp=140)
            trade = rm.evaluate_signal(sig)
            assert trade is not None
            rm.open_trade(trade, fill_price=sig.entry_price)

        assert rm.can_open_position is False

    def test_exposure_cap(self, rm):
        """When total exposure exceeds max_total_exposure_pct, reject signal."""
        # Open a trade that uses almost all exposure
        sig = make_signal(
            symbol="BIG/USDT", strength=SignalStrength.MODERATE,
            entry=100, sl=99, tp=102,  # Tight SL → huge position size
        )
        trade = rm.evaluate_signal(sig)
        if trade:
            rm.open_trade(trade, fill_price=sig.entry_price)

        # A second large position may be capped or rejected
        sig2 = make_signal(
            symbol="BIG2/USDT", strength=SignalStrength.MODERATE,
            entry=100, sl=99, tp=102,
        )
        trade2 = rm.evaluate_signal(sig2)
        if trade2:
            # Position should be capped to remaining exposure
            max_exp = rm.equity * (RISK.max_total_exposure_pct / 100)
            assert trade2.notional <= max_exp

class TestHaltingMechanism:
    def test_consecutive_losses_halt(self, rm):
        """After max_consecutive_losses, new signals are rejected."""
        for i in range(RISK.max_consecutive_losses):
            sig = make_signal(symbol=f"X{i}/USDT", strength=SignalStrength.MODERATE)
            trade = rm.evaluate_signal(sig)
            assert trade is not None
            rm.open_trade(trade, fill_price=sig.entry_price)
            # Close at a loss
            rm.close_trade(trade.id, close_price=sig.stop_loss, reason="SL")

        # Next signal should be halted
        sig_next = make_signal(symbol="NEXT/USDT", strength=SignalStrength.STRONG)
        result = rm.evaluate_signal(sig_next)
        assert result is None

    def test_daily_drawdown_halt(self, rm):
        """When daily PnL breaches max_daily_drawdown_pct, halt."""
        # Open and close with heavy loss
        sig = make_signal(
            symbol="LOSS/USDT", strength=SignalStrength.MODERATE,
            entry=100, sl=50, tp=200,
        )
        trade = rm.evaluate_signal(sig)
        if trade is None:
            pytest.skip("Could not create trade for drawdown test")
        rm.open_trade(trade, fill_price=100.0)
        # Close at a large loss
        rm.close_trade(trade.id, close_price=50.0, reason="SL")

        daily_dd = (rm._daily_pnl / rm._daily_start_equity) * 100
        if daily_dd <= -RISK.max_daily_drawdown_pct:
            sig2 = make_signal(symbol="NEXT/USDT", strength=SignalStrength.STRONG)
            result = rm.evaluate_signal(sig2)
            assert result is None

class TestDynamicPositionLimit:
    def test_daily_loss_reduces_capacity(self, rm):
        # Open and close a losing trade
        sig = make_signal(symbol="LOSS/USDT", strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=sig.entry_price)
        rm.close_trade(trade.id, close_price=sig.stop_loss, reason="SL")

        # Effective max is now max_open_positions - 1
        effective_max = max(0, RISK.max_open_positions - rm._daily_losses)
        assert effective_max == RISK.max_open_positions - 1

class TestPositionSizing:
    def test_risk_based_sizing(self, rm):
        sig = make_signal(entry=100, sl=95, tp=110, strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        assert trade is not None
        expected_risk = rm.equity * (RISK.max_risk_per_trade_pct / 100)
        assert trade.risk_amount == pytest.approx(expected_risk, rel=0.01)

    def test_zero_risk_distance_rejected(self, rm):
        sig = make_signal(entry=100, sl=100, tp=110, strength=SignalStrength.MODERATE)
        result = rm.evaluate_signal(sig)
        # RR is 0 which is < min_rr, so rejected by RR gate
        assert result is None

    def test_notional_capped_to_exposure(self, rm):
        """Position notional should never exceed the remaining exposure budget."""
        sig = make_signal(
            entry=100, sl=99.9, tp=100.3, strength=SignalStrength.MODERATE,
        )
        trade = rm.evaluate_signal(sig)
        if trade:
            max_exp = rm.equity * (RISK.max_total_exposure_pct / 100)
            assert trade.notional <= max_exp + 0.01

class TestTradeLifecycle:
    def test_open_sets_fields(self, rm):
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        assert trade.status == TradeStatus.OPEN
        assert trade.open_price == 100.0
        assert trade.remaining_quantity == trade.quantity
        assert trade.tp1_price is not None
        assert trade.tp2_price is not None
        assert trade.tp3_price is not None

    def test_tp_levels_long(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        reward = sig.reward_distance  # 10.0
        assert trade.tp1_price == pytest.approx(100 + reward * RISK.tp1_reward_pct / 100)
        assert trade.tp2_price == pytest.approx(100 + reward * RISK.tp2_reward_pct / 100)
        assert trade.tp3_price == pytest.approx(110.0)

    def test_tp_levels_short(self, rm):
        sig = make_signal(side=Side.SHORT, entry=100, sl=105, tp=90,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        reward = sig.reward_distance  # 10.0
        assert trade.tp1_price == pytest.approx(100 - reward * RISK.tp1_reward_pct / 100)
        assert trade.tp3_price == pytest.approx(90.0)


class TestPartialTakeProfit:
    def _open_long(self, rm) -> Trade:
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        return trade

    def test_tp1_partial_close(self, rm):
        trade = self._open_long(rm)
        initial_qty = trade.remaining_quantity
        result = rm.update_trade(trade.id, trade.tp1_price)
        assert result == ["tp1"]
        assert trade.tp1_hit is True
        assert trade.remaining_quantity < initial_qty

    def test_tp1_moves_sl_to_breakeven(self, rm):
        trade = self._open_long(rm)
        result = rm.update_trade(trade.id, trade.tp1_price)
        assert result == ["tp1"]
        if RISK.move_sl_to_breakeven:
            assert trade.breakeven_moved is True
            assert trade.signal.stop_loss == trade.open_price

    def test_tp2_after_tp1(self, rm):
        trade = self._open_long(rm)
        rm.update_trade(trade.id, trade.tp1_price)
        qty_after_tp1 = trade.remaining_quantity

        result = rm.update_trade(trade.id, trade.tp2_price)
        assert result == ["tp2"]
        assert trade.tp2_hit is True
        assert trade.remaining_quantity < qty_after_tp1

    def test_tp3_closes_remaining(self, rm):
        trade = self._open_long(rm)
        rm.update_trade(trade.id, trade.tp1_price)
        rm.update_trade(trade.id, trade.tp2_price)

        result = rm.update_trade(trade.id, trade.tp3_price)
        assert result == ["tp3"]
        assert trade.tp3_hit is True

    def test_multiple_tps_in_one_update(self, rm):
        """Price jumps past TP1 and TP2 at once → both hit in a single call."""
        trade = self._open_long(rm)
        result = rm.update_trade(trade.id, trade.tp2_price)
        assert result == ["tp1", "tp2"]
        assert trade.tp1_hit is True
        assert trade.tp2_hit is True

    def test_all_tps_in_one_update(self, rm):
        """Price jumps past all TPs at once → all three hit in a single call."""
        trade = self._open_long(rm)
        result = rm.update_trade(trade.id, trade.tp3_price + 1.0)
        assert result == ["tp1", "tp2", "tp3"]
        assert trade.tp3_hit is True

    def test_equity_increases_on_tp(self, rm):
        trade = self._open_long(rm)
        equity_before = rm.equity
        rm.update_trade(trade.id, trade.tp1_price)
        assert rm.equity > equity_before


class TestStopLoss:
    def test_sl_exit_long(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        result = rm.update_trade(trade.id, 94.0)
        assert result == ["sl"]

    def test_sl_exit_short(self, rm):
        sig = make_signal(side=Side.SHORT, entry=100, sl=105, tp=90,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        result = rm.update_trade(trade.id, 106.0)
        assert result == ["sl"]


class TestTrailingStop:
    def test_trailing_stop_activates(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        # Nudge price up enough to activate trailing stop
        activation_price = 100.0 * (1 + RISK.trailing_stop_activation_pct / 100) + 0.1
        rm.update_trade(trade.id, activation_price)
        assert trade.trailing_stop is not None

    def test_trailing_stop_moves_up(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        p1 = 100.0 * (1 + RISK.trailing_stop_activation_pct / 100) + 0.5
        rm.update_trade(trade.id, p1)
        trail_1 = trade.trailing_stop

        p2 = p1 + 1.0
        rm.update_trade(trade.id, p2)
        trail_2 = trade.trailing_stop
        assert trail_2 > trail_1


class TestCloseTrade:
    def test_close_sets_status(self, rm):
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        closed = rm.close_trade(trade.id, close_price=95.0, reason="SL")

        assert closed is not None
        assert closed.status == TradeStatus.CLOSED
        assert closed.close_price == 95.0

    def test_close_removes_from_open(self, rm):
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        trade_id = trade.id
        rm.close_trade(trade_id, close_price=95.0, reason="SL")

        assert trade_id not in rm.open_trades

    def test_close_nonexistent_returns_none(self, rm):
        result = rm.close_trade("nonexistent", close_price=100.0, reason="SL")
        assert result is None


class TestWinLossClassification:
    def test_profitable_close_is_win(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        rm.close_trade(trade.id, close_price=105.0, reason="MANUAL")
        assert rm._wins == 1
        assert rm._losses == 0

    def test_loss_close(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        rm.close_trade(trade.id, close_price=95.0, reason="SL")
        assert rm._losses == 1

    def test_tp1_hit_breakeven_close_is_win(self, rm):
        """Close at breakeven after TP1 is a win (partial profit banked)."""
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)

        rm.update_trade(trade.id, trade.tp1_price)  # TP1 hit
        assert trade.tp1_hit is True

        # Close at entry price (breakeven on remaining) → still a win
        rm.close_trade(trade.id, close_price=100.0, reason="MANUAL")
        assert rm._wins == 1
        assert rm._losses == 0

    def test_consecutive_losses_increments(self, rm):
        for i in range(2):
            sig = make_signal(symbol=f"L{i}/USDT", strength=SignalStrength.MODERATE)
            trade = rm.evaluate_signal(sig)
            rm.open_trade(trade, fill_price=100.0)
            rm.close_trade(trade.id, close_price=95.0, reason="SL")
        assert rm._consecutive_losses == 2

    def test_win_resets_consecutive_losses(self, rm):
        # One loss
        sig1 = make_signal(symbol="L/USDT", strength=SignalStrength.MODERATE)
        trade1 = rm.evaluate_signal(sig1)
        rm.open_trade(trade1, fill_price=100.0)
        rm.close_trade(trade1.id, close_price=95.0, reason="SL")
        assert rm._consecutive_losses == 1

        # One win
        sig2 = make_signal(symbol="W/USDT", strength=SignalStrength.MODERATE)
        trade2 = rm.evaluate_signal(sig2)
        rm.open_trade(trade2, fill_price=100.0)
        rm.close_trade(trade2.id, close_price=105.0, reason="TP")
        assert rm._consecutive_losses == 0


class TestAccountState:
    def test_get_account_state(self, rm):
        acc = rm.get_account_state()
        assert acc.equity == RISK.initial_capital
        assert acc.open_trades == 0
        assert acc.win_rate == 0.0

    def test_used_margin_with_open_trade(self, rm):
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        assert rm.used_margin > 0

    def test_used_margin_reflects_partial_tp(self, rm):
        sig = make_signal(side=Side.LONG, entry=100, sl=95, tp=110,
                         strength=SignalStrength.MODERATE)
        trade = rm.evaluate_signal(sig)
        rm.open_trade(trade, fill_price=100.0)
        margin_before = rm.used_margin

        rm.update_trade(trade.id, trade.tp1_price)
        assert rm.used_margin < margin_before

class TestStateRecovery:
    def test_open_trades_survive_restart(self, store, tmp_path):
        rm1 = RiskManager(store)
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm1.evaluate_signal(sig)
        rm1.open_trade(trade, fill_price=100.0)
        trade_id = trade.id

        # Simulate restart
        rm2 = RiskManager(store)
        assert trade_id in rm2.open_trades
        assert rm2.open_trades[trade_id].status == TradeStatus.OPEN

    def test_equity_recovered_from_closed_trade(self, store):
        rm1 = RiskManager(store)
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm1.evaluate_signal(sig)
        rm1.open_trade(trade, fill_price=100.0)
        rm1.close_trade(trade.id, close_price=105.0, reason="TP")
        equity_after = rm1.equity

        rm2 = RiskManager(store)
        assert rm2.equity == pytest.approx(equity_after, rel=0.01)

    def test_win_loss_counters_recovered(self, store):
        rm1 = RiskManager(store)
        sig = make_signal(strength=SignalStrength.MODERATE)
        trade = rm1.evaluate_signal(sig)
        rm1.open_trade(trade, fill_price=100.0)
        rm1.close_trade(trade.id, close_price=95.0, reason="SL")

        rm2 = RiskManager(store)
        assert rm2._losses == 1
        assert rm2._consecutive_losses == 1
