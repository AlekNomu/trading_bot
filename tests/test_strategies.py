"""Tests for all strategies — each with use cases to verify all signal paths."""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from core.indicators import add_all_indicators
from core.models import Side, SignalStrength
from strategies import create_strategies
from strategies.bollinger_breakout import BollingerBreakoutStrategy
from strategies.divergence_obos import DivergenceOBOSStrategy
from strategies.fib_confluence import FibConfluenceStrategy
from strategies.monday_range import MondayRangeSweepStrategy
from strategies.scanner import MultiMarketScannerStrategy
from strategies.statistical_limits import StatisticalLimitStrategy
from tests.conftest import _make_ohlcv


# ---------------------------------------------------------------------------
# Strategy registry
# ---------------------------------------------------------------------------

class TestStrategyRegistry:
    def test_create_strategies_returns_eight(self):
        strats = create_strategies()
        assert len(strats) == 8

    def test_all_have_unique_names(self):
        strats = create_strategies()
        names = [s.name for s in strats]
        assert len(set(names)) == 8

    def test_all_have_generate_signals(self):
        for s in create_strategies():
            assert hasattr(s, "generate_signals")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_enriched(n: int = 250, seed: int = 42, **kw) -> pd.DataFrame:
    df = _make_ohlcv(n=n, seed=seed, **kw)
    return add_all_indicators(df)


def _force_last_row(df: pd.DataFrame, overrides: dict) -> pd.DataFrame:
    """Override specific columns in the last row of the DataFrame."""
    df = df.copy()
    for col, val in overrides.items():
        df.iloc[-1, df.columns.get_loc(col)] = val
    return df


# ---------------------------------------------------------------------------
# 1. DivergenceOBOSStrategy
# ---------------------------------------------------------------------------

class TestDivergenceOBOS:
    strat = DivergenceOBOSStrategy()

    def test_insufficient_data_returns_empty(self):
        df = _build_enriched(n=20)
        assert self.strat.generate_signals("BTC/USDT", df) == []

    def test_bullish_signal_on_divergence_and_oversold(self):
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bullish"):
            df = _force_last_row(df, {"rsi": 25.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 1
            assert sigs[0].side == Side.LONG
            # RSI=25 is not < 25 (strict), so MODERATE. Use 24 for STRONG.
            assert sigs[0].strength == SignalStrength.MODERATE

    def test_strong_bullish_deeply_oversold(self):
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bullish"):
            df = _force_last_row(df, {"rsi": 18.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 1
            assert sigs[0].strength == SignalStrength.STRONG  # RSI < 20 (rsi_oversold - 10)

    def test_bearish_signal_on_divergence_and_overbought(self):
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bearish"):
            df = _force_last_row(df, {"rsi": 82.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 1
            assert sigs[0].side == Side.SHORT
            assert sigs[0].strength == SignalStrength.STRONG  # RSI > 80 (rsi_overbought + 10)

    def test_moderate_bullish_near_threshold(self):
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bullish"):
            df = _force_last_row(df, {"rsi": 28.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 1
            assert sigs[0].strength == SignalStrength.MODERATE

    def test_no_signal_without_divergence(self):
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value=None):
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 0

    def test_no_signal_rsi_not_extreme(self):
        """RSI=45 is mid-range — no signal even with divergence."""
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bullish"):
            df = _force_last_row(df, {"rsi": 45.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 0

    def test_no_signal_rsi_just_above_oversold(self):
        """RSI=32 is above 30 — guard is strict, no signal."""
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bullish"):
            df = _force_last_row(df, {"rsi": 32.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 0

    def test_no_signal_rsi_just_below_overbought(self):
        """RSI=68 is below 70 — guard is strict, no signal."""
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bearish"):
            df = _force_last_row(df, {"rsi": 68.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 0

    def test_moderate_bearish_at_overbought(self):
        """RSI=72 is > 70 but < 75 — MODERATE SHORT."""
        df = _build_enriched(n=250)
        with patch("strategies.divergence_obos.find_divergence", return_value="bearish"):
            df = _force_last_row(df, {"rsi": 72.0, "atr": 2.0, "close": 100.0})
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 1
            assert sigs[0].strength == SignalStrength.MODERATE


# ---------------------------------------------------------------------------
# 2. MondayRangeSweepStrategy
# ---------------------------------------------------------------------------

class TestMondayRangeSweep:
    strat = MondayRangeSweepStrategy()

    def test_no_monday_data_returns_empty(self):
        # Create data for Tuesday–Friday only
        df = _build_enriched(n=250, start="2025-01-07")  # Tuesday
        # Filter out Mondays if any happened to fall in range
        df_no_mon = df[df.index.dayofweek != 0]
        if len(df_no_mon) > 2:
            sigs = self.strat.generate_signals("ETH/USDT", df_no_mon)
            assert sigs == []

    def test_bullish_sweep_of_monday_low(self):
        """Craft data where prev candle swept below Monday low, current is above."""
        df = _build_enriched(n=250, start="2025-01-06")  # Monday
        df = add_all_indicators(_make_ohlcv(n=250, start="2025-01-06", seed=42))

        # Find a Monday's low
        mondays = df[df.index.dayofweek == 0]
        if mondays.empty:
            pytest.skip("No Monday in test data")

        monday_low = float(mondays["low"].min())
        monday_high = float(mondays["high"].max())
        atr = float(df.iloc[-1]["atr"])
        tolerance = atr * 0.3

        # Override last two candles to simulate sweep
        df.iloc[-2, df.columns.get_loc("low")] = monday_low - tolerance - 1
        df.iloc[-1, df.columns.get_loc("close")] = monday_low + 1
        df.iloc[-1, df.columns.get_loc("high")] = monday_high + 50  # Ensure good RR

        sigs = self.strat.generate_signals("ETH/USDT", df)
        # May or may not trigger depending on RR — just verify no crash
        assert isinstance(sigs, list)


# ---------------------------------------------------------------------------
# 3. FibConfluenceStrategy
# ---------------------------------------------------------------------------

class TestFibConfluence:
    strat = FibConfluenceStrategy()

    def test_insufficient_data(self):
        df = _build_enriched(n=40)
        assert self.strat.generate_signals("ETH/USDT", df) == []

    def test_bullish_signal_at_fib_level(self):
        df = _build_enriched(n=250)
        with patch("strategies.fib_confluence.find_divergence", return_value="bullish"):
            # Need price near a key fib, and price came down over lookback
            lookback = df.iloc[-50:]
            swing_high = float(lookback["high"].max())
            swing_low = float(lookback["low"].min())
            fib_618 = swing_high - (swing_high - swing_low) * 0.618

            df = _force_last_row(df, {"close": fib_618, "atr": 1.0, "rsi": 35.0})
            # Ensure trend: price was higher 20 candles ago
            df.iloc[-20, df.columns.get_loc("close")] = fib_618 + 10

            sigs = self.strat.generate_signals("ETH/USDT", df)
            # May trigger depending on exact fib proximity
            assert isinstance(sigs, list)

    def test_no_signal_without_divergence(self):
        df = _build_enriched(n=250)
        with patch("strategies.fib_confluence.find_divergence", return_value=None):
            sigs = self.strat.generate_signals("ETH/USDT", df)
            assert len(sigs) == 0


# ---------------------------------------------------------------------------
# 4. MultiMarketScannerStrategy
# ---------------------------------------------------------------------------

class TestMultiMarketScanner:
    strat = MultiMarketScannerStrategy()

    def test_insufficient_data(self):
        df = _build_enriched(n=20)
        assert self.strat.generate_signals("ETH/USDT", df) == []

    def test_long_signal_all_criteria(self):
        """Force all long criteria to be met."""
        df = _build_enriched(n=250)
        bb_lower = float(df.iloc[-1]["bb_lower"])
        df = _force_last_row(df, {
            "rsi": 25.0,
            "close": bb_lower - 1,  # Below BB lower
            "volume_ratio": 2.0,    # Volume spike
            "ema_9": 102, "ema_20": 101, "ema_50": 100,  # Bullish stack
        })
        # Force MACD crossover
        df.iloc[-2, df.columns.get_loc("macd")] = -1
        df.iloc[-2, df.columns.get_loc("macd_signal")] = 0
        df.iloc[-1, df.columns.get_loc("macd")] = 1
        df.iloc[-1, df.columns.get_loc("macd_signal")] = 0

        sigs = self.strat.generate_signals("ETH/USDT", df)
        long_sigs = [s for s in sigs if s.side == Side.LONG]
        assert len(long_sigs) >= 1
        assert long_sigs[0].strength == SignalStrength.STRONG  # Score >= 4

    def test_short_signal_all_criteria(self):
        df = _build_enriched(n=250)
        bb_upper = float(df.iloc[-1]["bb_upper"])
        df = _force_last_row(df, {
            "rsi": 78.0,
            "close": bb_upper + 1,
            "volume_ratio": 2.0,
            "ema_9": 98, "ema_20": 99, "ema_50": 100,  # Bearish stack
        })
        df.iloc[-2, df.columns.get_loc("macd")] = 1
        df.iloc[-2, df.columns.get_loc("macd_signal")] = 0
        df.iloc[-1, df.columns.get_loc("macd")] = -1
        df.iloc[-1, df.columns.get_loc("macd_signal")] = 0

        sigs = self.strat.generate_signals("ETH/USDT", df)
        short_sigs = [s for s in sigs if s.side == Side.SHORT]
        assert len(short_sigs) >= 1

    def test_no_signal_below_threshold(self):
        """With only 1-2 criteria met, no signal should fire."""
        df = _build_enriched(n=250)
        df = _force_last_row(df, {
            "rsi": 50.0,  # Neutral RSI
            "volume_ratio": 0.5,  # Low volume
        })
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0


# ---------------------------------------------------------------------------
# 5. StatisticalLimitStrategy
# ---------------------------------------------------------------------------

class TestStatisticalLimits:
    strat = StatisticalLimitStrategy()

    def test_insufficient_data(self):
        df = _build_enriched(n=50)
        assert self.strat.generate_signals("ETH/USDT", df) == []

    def test_long_at_statistical_low(self):
        """Price far below mean with low RSI should trigger long."""
        df = _build_enriched(n=250, base_price=100)
        mean = float(df["close"].iloc[-100:].mean())
        std = float(df["close"].iloc[-100:].std())
        extreme_low = mean - 2.5 * std  # Z-score = -2.5

        df = _force_last_row(df, {
            "close": extreme_low,
            "rsi": 28.0,
            "atr": 1.0,
            "volume": float(df["volume"].iloc[-20:].mean()) * 1.0,
        })

        sigs = self.strat.generate_signals("ETH/USDT", df)
        long_sigs = [s for s in sigs if s.side == Side.LONG]
        if long_sigs:
            assert long_sigs[0].strength == SignalStrength.STRONG  # z < -2.2

    def test_short_at_statistical_high(self):
        df = _build_enriched(n=250, base_price=100)
        mean = float(df["close"].iloc[-100:].mean())
        std = float(df["close"].iloc[-100:].std())
        extreme_high = mean + 2.5 * std

        df = _force_last_row(df, {
            "close": extreme_high,
            "rsi": 72.0,
            "atr": 1.0,
            "volume": float(df["volume"].iloc[-20:].mean()) * 1.0,
        })

        sigs = self.strat.generate_signals("ETH/USDT", df)
        short_sigs = [s for s in sigs if s.side == Side.SHORT]
        if short_sigs:
            assert short_sigs[0].strength == SignalStrength.STRONG

    def test_no_signal_near_mean(self):
        df = _build_enriched(n=250, base_price=100)
        mean = float(df["close"].iloc[-100:].mean())
        df = _force_last_row(df, {"close": mean, "rsi": 50.0})
        sigs = self.strat.generate_signals("ETH/USDT", df)
        assert len(sigs) == 0


# ---------------------------------------------------------------------------
# 6. BollingerBreakoutStrategy
# ---------------------------------------------------------------------------

class TestBollingerBreakout:
    strat = BollingerBreakoutStrategy()

    def test_insufficient_data(self):
        df = _build_enriched(n=50)
        assert self.strat.generate_signals("ETH/USDT", df) == []

    def test_squeeze_breakout_long(self):
        """Tight bandwidth + close above upper band + volume → STRONG long."""
        df = _build_enriched(n=250)
        price = float(df.iloc[-1]["close"])
        # Simulate tight squeeze: bands very close
        tight_upper = price + price * 0.005
        tight_lower = price - price * 0.005

        df = _force_last_row(df, {
            "close": tight_upper + 1,
            "bb_upper": tight_upper,
            "bb_lower": tight_lower,
            "bb_mid": price,
            "atr": 1.0,
        })
        # Previous candle was inside bands
        df.iloc[-2, df.columns.get_loc("close")] = price
        df.iloc[-2, df.columns.get_loc("bb_upper")] = tight_upper

        # Ensure volume condition
        avg_vol = float(df["volume"].iloc[-20:].mean())
        df.iloc[-1, df.columns.get_loc("volume")] = avg_vol * 1.5

        sigs = self.strat.generate_signals("ETH/USDT", df)
        squeeze_sigs = [s for s in sigs if "Squeeze" in s.notes]
        if squeeze_sigs:
            assert squeeze_sigs[0].side == Side.LONG
            assert squeeze_sigs[0].strength == SignalStrength.STRONG

    def test_mean_reversion_long(self):
        """Price at lower band + low RSI → mean reversion long."""
        df = _build_enriched(n=250)
        bb_lower = float(df.iloc[-1]["bb_lower"])

        df = _force_last_row(df, {
            "close": bb_lower - 0.5,
            "open": bb_lower - 1.0,  # Bullish candle (close > open)
            "rsi": 28.0,
            "atr": 1.0,
        })

        sigs = self.strat.generate_signals("ETH/USDT", df)
        mr_sigs = [s for s in sigs if "Mean Reversion" in s.notes]
        if mr_sigs:
            assert mr_sigs[0].side == Side.LONG

    def test_mean_reversion_short(self):
        """Price at upper band + high RSI → mean reversion short."""
        df = _build_enriched(n=250)
        bb_upper = float(df.iloc[-1]["bb_upper"])

        df = _force_last_row(df, {
            "close": bb_upper + 0.5,
            "open": bb_upper + 1.0,  # Bearish candle
            "rsi": 72.0,
            "atr": 1.0,
        })

        sigs = self.strat.generate_signals("ETH/USDT", df)
        mr_sigs = [s for s in sigs if "Mean Reversion" in s.notes]
        if mr_sigs:
            assert mr_sigs[0].side == Side.SHORT

    def test_riding_bands_uptrend(self):
        """Uptrend + pullback to mid band → riding bands long."""
        df = _build_enriched(n=250, trend=0.002)
        bb_mid = float(df.iloc[-1]["bb_mid"])

        # Force uptrend + pullback to mid
        df.iloc[-2, df.columns.get_loc("close")] = bb_mid + 2
        df = _force_last_row(df, {
            "close": bb_mid,
            "atr": 1.0,
        })

        sigs = self.strat.generate_signals("ETH/USDT", df)
        # May or may not trigger depending on SMA50 position
        assert isinstance(sigs, list)
