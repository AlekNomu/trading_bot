"""
Shared fixtures for the test suite.

All OHLCV data is synthetic — no network calls, no chart files.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from core.models import Side, Signal, SignalStrength, Trade, TradeStatus


# ---------------------------------------------------------------------------
# OHLCV DataFrame builders
# ---------------------------------------------------------------------------

def _make_ohlcv(
    n: int = 250,
    base_price: float = 100.0,
    trend: float = 0.0,
    volatility: float = 0.02,
    start: str = "2025-01-01",
    freq: str = "1h",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic OHLCV DataFrame for testing."""
    rng = np.random.default_rng(seed)
    closes = [base_price]
    for _ in range(n - 1):
        ret = trend + volatility * rng.standard_normal()
        closes.append(closes[-1] * (1 + ret))

    closes = np.array(closes)
    bar_range = closes * volatility
    highs = closes + rng.uniform(0.2, 0.8, n) * bar_range
    lows = closes - rng.uniform(0.2, 0.8, n) * bar_range
    opens = np.roll(closes, 1)
    opens[0] = base_price
    volumes = rng.uniform(1000, 5000, n)

    idx = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )


@pytest.fixture()
def ohlcv_df() -> pd.DataFrame:
    """250-candle neutral OHLCV — enough for all indicators."""
    return _make_ohlcv(n=250)


@pytest.fixture()
def enriched_df(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    from core.indicators import add_all_indicators
    return add_all_indicators(ohlcv_df.copy())


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """Only 20 candles — too few for most strategies."""
    return _make_ohlcv(n=20)


@pytest.fixture()
def bullish_df() -> pd.DataFrame:
    """Strong uptrend data."""
    return _make_ohlcv(n=250, trend=0.003, seed=99)


@pytest.fixture()
def bearish_df() -> pd.DataFrame:
    """Strong downtrend data."""
    return _make_ohlcv(n=250, trend=-0.003, seed=77)


# ---------------------------------------------------------------------------
# Signal / Trade factories
# ---------------------------------------------------------------------------

def make_signal(
    symbol: str = "ETH/USDT",
    side: Side = Side.LONG,
    strategy: str = "test_strategy",
    strength: SignalStrength = SignalStrength.MODERATE,
    entry: float = 100.0,
    sl: float = 95.0,
    tp: float = 110.0,
    **kwargs,
) -> Signal:
    return Signal(
        symbol=symbol,
        side=side,
        strategy=strategy,
        strength=strength,
        entry_price=entry,
        stop_loss=sl,
        take_profit=tp,
        **kwargs,
    )


def make_trade(
    signal: Signal | None = None,
    trade_id: str = "test-001",
    quantity: float = 1.0,
    notional: float = 100.0,
    risk_amount: float = 5.0,
    status: TradeStatus = TradeStatus.PENDING,
) -> Trade:
    if signal is None:
        signal = make_signal()
    return Trade(
        id=trade_id,
        signal=signal,
        quantity=quantity,
        notional=notional,
        risk_amount=risk_amount,
        status=status,
    )
