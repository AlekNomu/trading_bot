"""Tests for Strategy 7 — Shrink Volume Pullback."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.indicators import add_all_indicators
from core.models import Side, SignalStrength
from strategies.shrink_pullback import (
    EMA_PROXIMITY_PCT,
    MIN_CANDLES,
    VOLUME_LOOKBACK,
    VOLUME_SHRINK_RATIO,
    ShrinkPullbackStrategy,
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


def _set_declining_volume(df: pd.DataFrame, lookback: int = VOLUME_LOOKBACK) -> pd.DataFrame:
    """Set last `lookback` candles to have strictly declining volume."""
    df = df.copy()
    base = 3000.0
    for i in range(lookback):
        idx = -(lookback - i)
        df.iloc[idx, df.columns.get_loc("volume")] = base - i * 400
    # Recompute volume_sma and volume_ratio after manual volume changes
    df["volume_sma"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma"]
    return df


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestShrinkPullbackBasics:
    strat = ShrinkPullbackStrategy()

    def test_name(self):
        assert self.strat.name == "shrink_pullback"

    def test_insufficient_data_returns_empty(self):
        df = _build_enriched(n=100)
        assert self.strat.generate_signals("ETH/USDT", df) == []

    def test_no_signal_when_volume_too_high(self):
        """High volume ratio should reject — no shrink detected."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {
            "volume_ratio": 1.5,
            "ema_20": 100, "ema_50": 99, "ema_200": 95,
            "close": 100.5,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_signal_when_no_trend(self):
        """EMA20 ≈ EMA50 (no clear trend) + price far from both → no signal."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {
            "volume_ratio": 0.5,
            "ema_20": 100.0, "ema_50": 100.0, "ema_200": 95.0,
            "close": 110.0,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0


class TestShrinkPullbackLong:
    strat = ShrinkPullbackStrategy()

    def test_long_pullback_to_ema50(self):
        """Uptrend + price near EMA50 + declining volume + above EMA200 → LONG STRONG."""
        df = _build_enriched(n=250)
        ema50_val = 97.0
        price = ema50_val * (1 + EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 90.0,
            "atr": 2.0,
            "rsi": 50.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].side == Side.LONG
        assert sigs[0].strength == SignalStrength.STRONG
        assert "EMA50" in sigs[0].notes

    def test_no_long_near_ema20_only(self):
        """Price near EMA20 but far from EMA50 → no signal (EMA20 removed)."""
        df = _build_enriched(n=250)
        ema20_val = 100.0
        price = ema20_val * (1 + EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": ema20_val,
            "ema_50": 95.0,
            "ema_200": 90.0,
            "atr": 2.0,
            "rsi": 50.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_signal_when_volume_not_declining(self):
        """Near EMA50 but volume not declining → no signal."""
        df = _build_enriched(n=250)
        ema50_val = 97.0
        price = ema50_val * (1 + EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 90.0,
            "atr": 2.0,
            "volume_ratio": 0.5,
            "rsi": 50.0,
        })
        # Force non-declining volume (ascending)
        for i in range(VOLUME_LOOKBACK):
            idx = -(VOLUME_LOOKBACK - i)
            df.iloc[idx, df.columns.get_loc("volume")] = 1000 + i * 500

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_long_when_rsi_overbought(self):
        """Uptrend pullback but RSI already overbought → no signal."""
        df = _build_enriched(n=250)
        ema50_val = 97.0
        price = ema50_val * (1 + EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 90.0,
            "atr": 2.0,
            "rsi": 75.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_long_when_price_below_ema50(self):
        """Price below EMA50 in uptrend → no signal (pullback overshot)."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {
            "close": 95.0,
            "ema_20": 100.0,
            "ema_50": 98.0,
            "ema_200": 90.0,
            "volume_ratio": 0.5,
            "atr": 2.0,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_long_when_price_too_far_above_ema50(self):
        """Price well above EMA50 → not a pullback, no signal."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {
            "close": 110.0,
            "ema_20": 105.0,
            "ema_50": 98.0,
            "ema_200": 90.0,
            "volume_ratio": 0.5,
            "atr": 2.0,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_long_when_price_below_ema200(self):
        """Uptrend on short EMAs but price below EMA200 → blocked by macro filter."""
        df = _build_enriched(n=250)
        ema50_val = 97.0
        price = ema50_val * (1 + EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 110.0,
            "atr": 2.0,
            "volume_ratio": 0.5,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0


class TestShrinkPullbackShort:
    strat = ShrinkPullbackStrategy()

    def test_short_pullback_to_ema50(self):
        """Downtrend + price near EMA50 from below + declining volume + below EMA200 → SHORT STRONG."""
        df = _build_enriched(n=250)
        ema50_val = 103.0
        price = ema50_val * (1 - EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 110.0,
            "atr": 2.0,
            "rsi": 50.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 1
        assert sigs[0].side == Side.SHORT
        assert sigs[0].strength == SignalStrength.STRONG
        assert "EMA50" in sigs[0].notes

    def test_no_short_near_ema20_only(self):
        """Price near EMA20 but far from EMA50 → no signal (EMA20 removed)."""
        df = _build_enriched(n=250)
        ema20_val = 100.0
        price = ema20_val * (1 - EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": ema20_val,
            "ema_50": 105.0,
            "ema_200": 110.0,
            "atr": 2.0,
            "rsi": 50.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_short_when_price_above_ema50(self):
        """Price above EMA50 in downtrend → pullback overshot, no signal."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {
            "close": 105.0,
            "ema_20": 100.0,
            "ema_50": 103.0,
            "ema_200": 110.0,
            "volume_ratio": 0.5,
            "atr": 2.0,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_short_when_rsi_oversold(self):
        """Downtrend pullback but RSI already oversold → no signal."""
        df = _build_enriched(n=250)
        ema50_val = 103.0
        price = ema50_val * (1 - EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 110.0,
            "atr": 2.0,
            "rsi": 25.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0

    def test_no_short_when_price_above_ema200(self):
        """Downtrend on short EMAs but price above EMA200 → blocked by macro filter."""
        df = _build_enriched(n=250)
        ema50_val = 103.0
        price = ema50_val * (1 - EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 90.0,
            "atr": 2.0,
            "volume_ratio": 0.5,
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0


class TestShrinkPullbackSignalProperties:
    strat = ShrinkPullbackStrategy()

    def test_long_sl_and_tp_are_correct(self):
        """SL below entry, TP above entry, using ATR-based distances."""
        df = _build_enriched(n=250)
        ema50_val = 98.0
        price = ema50_val * (1 + EMA_PROXIMITY_PCT / 200)
        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 90.0,
            "atr": 2.0,
            "rsi": 50.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 1
        sig = sigs[0]
        assert sig.stop_loss < sig.entry_price
        assert sig.take_profit > sig.entry_price
        assert sig.rr_ratio >= 2.0

    def test_short_sl_and_tp_are_correct(self):
        df = _build_enriched(n=250)
        ema50_val = 103.0
        price = ema50_val * (1 - EMA_PROXIMITY_PCT / 200)

        df = _force_last_row(df, {
            "close": price,
            "ema_20": 100.0,
            "ema_50": ema50_val,
            "ema_200": 110.0,
            "atr": 2.0,
            "rsi": 50.0,
        })
        df = _set_declining_volume(df)
        df = _force_last_row(df, {"volume_ratio": 0.5})

        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 1
        sig = sigs[0]
        assert sig.stop_loss > sig.entry_price
        assert sig.take_profit < sig.entry_price
        assert sig.rr_ratio >= 2.0
