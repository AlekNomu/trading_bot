"""Tests for Strategy 8 — Range Trading (BTC & ETH only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.indicators import add_all_indicators
from core.models import Side, SignalStrength
from config import INDICATORS as IND
from strategies.range_trading import (
    ALLOWED_SYMBOLS,
    BB_PCT_LONG,
    BB_PCT_SHORT,
    BB_WIDTH_MAX,
    EMA_CONVERGENCE_PCT,
    MIN_CANDLES,
    MIN_TOUCHES,
    RANGE_LOOKBACK,
    STOCH_OVERBOUGHT,
    STOCH_OVERSOLD,
    TOUCH_ZONE_PCT,
    RangeTradingStrategy,
)
from tests.conftest import _make_ohlcv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_enriched(n: int = 250, **kw) -> pd.DataFrame:
    df = _make_ohlcv(n=n, **kw)
    return add_all_indicators(df)


def _force_last_row(df: pd.DataFrame, overrides: dict) -> pd.DataFrame:
    df = df.copy()
    for col, val in overrides.items():
        df.iloc[-1, df.columns.get_loc(col)] = val
    return df


def _force_range_touches(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the last RANGE_LOOKBACK candles have enough upper/lower zone touches."""
    df = df.copy()
    # Put MIN_TOUCHES candles in lower zone and MIN_TOUCHES in upper zone
    for i in range(MIN_TOUCHES):
        idx_low = -(RANGE_LOOKBACK - i)
        df.iloc[idx_low, df.columns.get_loc("bb_pct")] = 0.05
    for i in range(MIN_TOUCHES):
        idx_high = -(RANGE_LOOKBACK - MIN_TOUCHES - i)
        df.iloc[idx_high, df.columns.get_loc("bb_pct")] = 0.95
    return df


def _setup_ranging_long(df: pd.DataFrame) -> pd.DataFrame:
    """Configure last row for a valid long signal in a ranging market."""
    df = _force_range_touches(df)
    return _force_last_row(df, {
        "bb_pct": 0.05,
        "bb_width": 0.03,
        "bb_upper": 105.0,
        "bb_mid": 100.0,
        "bb_lower": 95.0,
        "close": 95.5,
        "ema_20": 100.0,
        "ema_50": 100.5,
        "atr": 1.0,
        "rsi": 30.0,
        "stoch_k": 20.0,
    })


def _setup_ranging_short(df: pd.DataFrame) -> pd.DataFrame:
    """Configure last row for a valid short signal in a ranging market."""
    df = _force_range_touches(df)
    return _force_last_row(df, {
        "bb_pct": 0.95,
        "bb_width": 0.03,
        "bb_upper": 105.0,
        "bb_mid": 100.0,
        "bb_lower": 95.0,
        "close": 104.5,
        "ema_20": 100.0,
        "ema_50": 100.5,
        "atr": 1.0,
        "rsi": 70.0,
        "stoch_k": 80.0,
    })


# ---------------------------------------------------------------------------
# Tests — Basics
# ---------------------------------------------------------------------------

class TestRangeTradingBasics:
    strat = RangeTradingStrategy()

    def test_name(self):
        assert self.strat.name == "range_trading"

    def test_rejects_altcoins(self):
        """Only BTC/USDT and ETH/USDT are allowed."""
        df = _build_enriched(n=250)
        for sym in ["SOL/USDT", "DOGE/USDT", "ADA/USDT", "LINK/USDT"]:
            assert self.strat.generate_signals(sym, df) == []

    def test_accepts_btc_and_eth(self):
        assert "BTC/USDT" in ALLOWED_SYMBOLS
        assert "ETH/USDT" in ALLOWED_SYMBOLS

    def test_insufficient_data_returns_empty(self):
        df = _build_enriched(n=50)
        assert self.strat.generate_signals("BTC/USDT", df) == []

    def test_no_signal_when_bb_width_too_high(self):
        """Wide BB = volatile market, not a range."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {"bb_width": 0.10})
        assert self.strat.generate_signals("BTC/USDT", df) == []

    def test_no_signal_when_strong_trend(self):
        """EMA20 far from EMA50 = trending, not ranging."""
        df = _build_enriched(n=250)
        df = _force_range_touches(df)
        df = _force_last_row(df, {
            "bb_width": 0.03,
            "bb_pct": 0.05,
            "ema_20": 110.0,
            "ema_50": 100.0,
        })
        assert self.strat.generate_signals("BTC/USDT", df) == []

    def test_no_signal_without_range_touches(self):
        """No historical touches of both zones → range not confirmed."""
        df = _build_enriched(n=250)
        # Force all bb_pct in lookback window to mid-range (no touches)
        for i in range(RANGE_LOOKBACK):
            df.iloc[-(i + 1), df.columns.get_loc("bb_pct")] = 0.50
        df = _force_last_row(df, {
            "bb_width": 0.03,
            "bb_pct": 0.05,
            "ema_20": 100.0,
            "ema_50": 100.5,
        })
        assert self.strat.generate_signals("BTC/USDT", df) == []

    def test_no_signal_in_middle_of_range(self):
        """Price in the middle of the range → no entry."""
        df = _build_enriched(n=250)
        df = _force_range_touches(df)
        df = _force_last_row(df, {
            "bb_width": 0.03,
            "bb_pct": 0.50,
            "ema_20": 100.0,
            "ema_50": 100.5,
        })
        assert self.strat.generate_signals("BTC/USDT", df) == []


# ---------------------------------------------------------------------------
# Tests — Long signals
# ---------------------------------------------------------------------------

class TestRangeTradingLong:
    strat = RangeTradingStrategy()

    def test_long_at_support(self):
        """Price near lower band in confirmed range → LONG."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].side == Side.LONG
        assert "Range LONG" in sigs[0].notes

    def test_long_strong_when_rsi_and_stoch_oversold(self):
        """RSI < rsi_oversold AND StochK < 25 → STRONG."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        df = _force_last_row(df, {"rsi": 25.0, "stoch_k": 15.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.STRONG

    def test_long_moderate_when_only_rsi_oversold(self):
        """RSI < rsi_oversold but StochK > 25 → MODERATE."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        df = _force_last_row(df, {"rsi": 25.0, "stoch_k": 50.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.MODERATE

    def test_long_moderate_when_only_stoch_oversold(self):
        """StochK < 25 but RSI > rsi_oversold → MODERATE."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        df = _force_last_row(df, {"rsi": 40.0, "stoch_k": 18.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.MODERATE

    def test_long_weak_when_no_oscillator_confirmation(self):
        """Neither RSI nor Stochastic in oversold territory → WEAK."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        df = _force_last_row(df, {"rsi": 45.0, "stoch_k": 50.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.WEAK

    def test_long_tp_at_upper_band(self):
        """Take profit targets the upper band."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].take_profit == 105.0  # bb_upper

    def test_long_sl_below_lower_band(self):
        """Stop loss is below the lower band (bb_lower - atr)."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].stop_loss == 94.0  # bb_lower(95) - atr(1)

    def test_long_works_for_eth(self):
        """ETH/USDT is also allowed."""
        df = _build_enriched(n=250)
        df = _setup_ranging_long(df)
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].side == Side.LONG


# ---------------------------------------------------------------------------
# Tests — Short signals
# ---------------------------------------------------------------------------

class TestRangeTradingShort:
    strat = RangeTradingStrategy()

    def test_short_at_resistance(self):
        """Price near upper band in confirmed range → SHORT."""
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].side == Side.SHORT
        assert "Range SHORT" in sigs[0].notes

    def test_short_strong_when_rsi_and_stoch_overbought(self):
        """RSI > rsi_overbought AND StochK > 75 → STRONG."""
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        df = _force_last_row(df, {"rsi": 75.0, "stoch_k": 85.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.STRONG

    def test_short_moderate_when_only_rsi_overbought(self):
        """RSI > rsi_overbought but StochK < 75 → MODERATE."""
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        df = _force_last_row(df, {"rsi": 75.0, "stoch_k": 50.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.MODERATE

    def test_short_weak_when_no_oscillator_confirmation(self):
        """Neither RSI nor Stochastic overbought → WEAK."""
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        df = _force_last_row(df, {"rsi": 55.0, "stoch_k": 50.0})
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].strength == SignalStrength.WEAK

    def test_short_tp_at_lower_band(self):
        """Take profit targets the lower band."""
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].take_profit == 95.0  # bb_lower

    def test_short_sl_above_upper_band(self):
        """Stop loss is above the upper band (bb_upper + atr)."""
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].stop_loss == 106.0  # bb_upper(105) + atr(1)

    def test_short_works_for_eth(self):
        df = _build_enriched(n=250)
        df = _setup_ranging_short(df)
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].side == Side.SHORT


# ---------------------------------------------------------------------------
# Tests — R:R filter
# ---------------------------------------------------------------------------

class TestRangeTradingRR:
    strat = RangeTradingStrategy()

    def test_no_signal_when_rr_too_low(self):
        """Tight range with wide ATR → R:R below minimum → rejected."""
        df = _build_enriched(n=250)
        df = _force_range_touches(df)
        df = _force_last_row(df, {
            "bb_pct": 0.05,
            "bb_width": 0.03,
            "bb_upper": 101.0,
            "bb_mid": 100.0,
            "bb_lower": 99.0,
            "close": 99.1,
            "ema_20": 100.0,
            "ema_50": 100.2,
            "atr": 5.0,  # SL at 94.0, risk=5.1 but reward only 1.9 → RR < 1
            "rsi": 30.0,
            "stoch_k": 20.0,
        })
        sigs = self.strat.generate_signals("BTC/USDT", df)
        assert len(sigs) == 0
