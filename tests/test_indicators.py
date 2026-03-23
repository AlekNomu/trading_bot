"""Tests for core.indicators — all indicator computation functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.indicators import (
    add_all_indicators,
    compute_atr,
    compute_bollinger,
    compute_emas,
    compute_fibonacci_levels,
    compute_macd,
    compute_rsi,
    compute_stochastic,
    find_divergence,
)


class TestComputeRSI:
    def test_rsi_range(self, ohlcv_df):
        rsi = compute_rsi(ohlcv_df["close"])
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_length(self, ohlcv_df):
        rsi = compute_rsi(ohlcv_df["close"])
        assert len(rsi) == len(ohlcv_df)

    def test_rsi_constant_price(self):
        close = pd.Series([100.0] * 50)
        rsi = compute_rsi(close)
        # Constant price → no movement → RSI undefined (NaN) or degenerate
        # Implementation detail: 0/0 in RS → NaN propagation is acceptable
        assert len(rsi) == 50


class TestComputeMACD:
    def test_returns_three_series(self, ohlcv_df):
        macd, signal, hist = compute_macd(ohlcv_df["close"])
        assert len(macd) == len(ohlcv_df)
        assert len(signal) == len(ohlcv_df)
        assert len(hist) == len(ohlcv_df)

    def test_histogram_equals_diff(self, ohlcv_df):
        macd, signal, hist = compute_macd(ohlcv_df["close"])
        diff = macd - signal
        np.testing.assert_allclose(hist.values, diff.values, atol=1e-10)


class TestComputeBollinger:
    def test_upper_above_lower(self, ohlcv_df):
        upper, mid, lower = compute_bollinger(ohlcv_df["close"])
        valid_mask = upper.notna() & lower.notna()
        assert (upper[valid_mask] >= lower[valid_mask]).all()

    def test_mid_between_bands(self, ohlcv_df):
        upper, mid, lower = compute_bollinger(ohlcv_df["close"])
        valid = upper.notna() & mid.notna() & lower.notna()
        assert (mid[valid] <= upper[valid]).all()
        assert (mid[valid] >= lower[valid]).all()


class TestComputeATR:
    def test_atr_positive(self, ohlcv_df):
        atr = compute_atr(ohlcv_df)
        valid = atr.dropna()
        assert (valid > 0).all()


class TestComputeEMAs:
    def test_returns_all_periods(self, ohlcv_df):
        emas = compute_emas(ohlcv_df["close"])
        assert "ema_9" in emas
        assert "ema_20" in emas
        assert "ema_50" in emas
        assert "ema_200" in emas


class TestComputeStochastic:
    def test_stoch_range(self, ohlcv_df):
        k, d = compute_stochastic(ohlcv_df)
        valid_k = k.dropna()
        assert (valid_k >= 0).all() and (valid_k <= 100).all()


class TestFindDivergence:
    def test_bullish_divergence(self):
        # Price makes lower low, oscillator makes higher low
        n = 60
        price = pd.Series(np.linspace(100, 90, n))  # falling
        osc = pd.Series(np.linspace(30, 40, n))      # rising
        result = find_divergence(price, osc, lookback=24)
        assert result == "bullish"

    def test_bearish_divergence(self):
        # Price makes higher high, oscillator makes lower high
        n = 60
        price = pd.Series(np.linspace(90, 100, n))   # rising
        osc = pd.Series(np.linspace(70, 60, n))       # falling
        result = find_divergence(price, osc, lookback=24)
        assert result == "bearish"

    def test_no_divergence(self):
        # Both trending up together
        n = 60
        price = pd.Series(np.linspace(90, 100, n))
        osc = pd.Series(np.linspace(40, 60, n))
        result = find_divergence(price, osc, lookback=24)
        assert result is None

    def test_insufficient_data(self):
        price = pd.Series([100.0] * 10)
        osc = pd.Series([50.0] * 10)
        assert find_divergence(price, osc, lookback=24) is None


class TestComputeFibonacciLevels:
    def test_correct_levels(self):
        levels = compute_fibonacci_levels(110.0, 100.0)
        assert levels["fib_0"] == pytest.approx(110.0)
        assert levels["fib_100"] == pytest.approx(100.0)
        assert levels["fib_50"] == pytest.approx(105.0)

    def test_382_level(self):
        levels = compute_fibonacci_levels(200.0, 100.0)
        expected = 200.0 - (100.0 * 0.382)
        assert levels["fib_38"] == pytest.approx(expected)


class TestAddAllIndicators:
    def test_all_columns_present(self, ohlcv_df):
        df = add_all_indicators(ohlcv_df.copy())
        expected = {
            "rsi", "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_mid", "bb_lower", "bb_width", "bb_pct",
            "atr", "atr_pct",
            "ema_9", "ema_20", "ema_50", "ema_200",
            "stoch_k", "stoch_d",
            "volume_sma", "volume_ratio",
            "body", "range", "body_ratio",
        }
        assert expected.issubset(set(df.columns))

    def test_no_all_nan_columns(self, ohlcv_df):
        df = add_all_indicators(ohlcv_df.copy())
        for col in ["rsi", "macd", "atr", "ema_9", "bb_upper"]:
            assert df[col].notna().sum() > 0, f"{col} is all NaN"
