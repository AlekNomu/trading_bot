"""Tests for persistence.trade_store — SQLite round-trip."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.models import Side, Signal, SignalStrength, Trade, TradeStatus
from persistence.trade_store import TradeStore
from tests.conftest import make_signal, make_trade


@pytest.fixture()
def store(tmp_path: Path) -> TradeStore:
    return TradeStore(tmp_path / "test.db")


def _open_trade(sig: Signal | None = None) -> Trade:
    if sig is None:
        sig = make_signal()
    trade = make_trade(signal=sig, trade_id="t-001")
    trade.status = TradeStatus.OPEN
    trade.open_price = sig.entry_price
    trade.opened_at = datetime.now(timezone.utc)
    trade.remaining_quantity = trade.quantity
    trade.remaining_notional = trade.notional
    return trade


class TestUpsert:
    def test_insert_and_load(self, store):
        trade = _open_trade()
        store.upsert(trade)

        loaded = store.load_open_trades()
        assert len(loaded) == 1
        assert loaded[0].id == trade.id
        assert loaded[0].signal.symbol == trade.signal.symbol

    def test_update_on_conflict(self, store):
        trade = _open_trade()
        store.upsert(trade)

        trade.tp1_hit = True
        store.upsert(trade)

        loaded = store.load_open_trades()
        assert len(loaded) == 1
        assert loaded[0].tp1_hit is True


class TestLoadOpenTrades:
    def test_only_open_returned(self, store):
        t1 = _open_trade()
        t1.id = "open-1"
        store.upsert(t1)

        t2 = _open_trade()
        t2.id = "closed-1"
        t2.status = TradeStatus.CLOSED
        t2.closed_at = datetime.now(timezone.utc)
        store.upsert(t2)

        open_trades = store.load_open_trades()
        assert len(open_trades) == 1
        assert open_trades[0].id == "open-1"


class TestLoadClosedTrades:
    def test_closed_trades_chronological(self, store):
        for i in range(3):
            t = _open_trade()
            t.id = f"closed-{i}"
            t.status = TradeStatus.CLOSED
            t.closed_at = datetime(2025, 1, 1 + i, tzinfo=timezone.utc)
            store.upsert(t, equity_after=1000 + i * 10)

        closed = store.load_closed_trades()
        assert len(closed) == 3
        assert closed[0].id == "closed-0"
        assert closed[-1].id == "closed-2"


class TestLoadLastEquity:
    def test_returns_latest_equity(self, store):
        for i in range(3):
            t = _open_trade()
            t.id = f"t-{i}"
            t.status = TradeStatus.CLOSED
            t.closed_at = datetime(2025, 1, 1 + i, tzinfo=timezone.utc)
            store.upsert(t, equity_after=1000 + i * 50)

        last = store.load_last_equity()
        assert last == pytest.approx(1100.0)

    def test_returns_none_when_empty(self, store):
        assert store.load_last_equity() is None


class TestRoundTrip:
    def test_all_fields_preserved(self, store):
        sig = make_signal(
            symbol="SOL/USDT", side=Side.SHORT, strategy="fib",
            strength=SignalStrength.STRONG, entry=150, sl=160, tp=130,
        )
        trade = Trade(
            id="rt-001", signal=sig, quantity=0.5, notional=75.0, risk_amount=5.0,
            status=TradeStatus.OPEN, open_price=150.0,
            opened_at=datetime(2025, 3, 1, 12, 0, tzinfo=timezone.utc),
            tp1_price=145.0, tp2_price=140.0, tp3_price=130.0,
            tp1_hit=True, tp2_hit=False, tp3_hit=False,
            remaining_quantity=0.25, remaining_notional=37.5,
            breakeven_moved=True, trailing_stop=148.0,
            pnl=2.5, pnl_pct=3.33,
        )
        store.upsert(trade)

        loaded = store.load_open_trades()[0]
        assert loaded.signal.side == Side.SHORT
        assert loaded.signal.strategy == "fib"
        assert loaded.tp1_hit is True
        assert loaded.tp2_hit is False
        assert loaded.breakeven_moved is True
        assert loaded.trailing_stop == pytest.approx(148.0)
        assert loaded.remaining_quantity == pytest.approx(0.25)
