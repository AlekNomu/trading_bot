"""
Indicator computation engine.

Implements all indicators purely with pandas / numpy so the bot
works without TA-Lib.  When TA-Lib IS installed the functions
delegate to it for speed (optional upgrade path).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import INDICATORS as CFG
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional TA-Lib acceleration
# ---------------------------------------------------------------------------
try:
    import talib as _talib  # type: ignore
    _TALIB = True
except ModuleNotFoundError:
    _TALIB = False


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def _true_range(df: pd.DataFrame) -> pd.Series:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


# ---------------------------------------------------------------------------
# Public indicator functions
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = CFG.rsi_period) -> pd.Series:
    if _TALIB:
        return pd.Series(_talib.RSI(close.values, timeperiod=period), index=close.index)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(
    close: pd.Series,
    fast: int = CFG.macd_fast,
    slow: int = CFG.macd_slow,
    signal: int = CFG.macd_signal,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (macd_line, signal_line, histogram)."""
    if _TALIB:
        m, s, h = _talib.MACD(close.values, fastperiod=fast, slowperiod=slow, signalperiod=signal)
        idx = close.index
        return pd.Series(m, index=idx), pd.Series(s, index=idx), pd.Series(h, index=idx)
    macd_line = _ema(close, fast) - _ema(close, slow)
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger(
    close: pd.Series,
    period: int = CFG.bb_period,
    std_dev: float = CFG.bb_std,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (upper, middle, lower)."""
    middle = _sma(close, period)
    std = close.rolling(period).std()
    return middle + std_dev * std, middle, middle - std_dev * std


def compute_atr(df: pd.DataFrame, period: int = CFG.atr_period) -> pd.Series:
    if _TALIB:
        return pd.Series(
            _talib.ATR(df["high"].values, df["low"].values, df["close"].values, timeperiod=period),
            index=df.index,
        )
    tr = _true_range(df)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def compute_emas(close: pd.Series, periods: List[int] = CFG.ema_periods) -> Dict[str, pd.Series]:
    return {f"ema_{p}": _ema(close, p) for p in periods}


def compute_stochastic(
    df: pd.DataFrame, k_period: int = 14, d_period: int = 3
) -> Tuple[pd.Series, pd.Series]:
    """Returns (%K, %D)."""
    low_min = df["low"].rolling(k_period).min()
    high_max = df["high"].rolling(k_period).max()
    k = 100 * (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = _sma(k, d_period)
    return k, d


def find_divergence(
    close: pd.Series,
    oscillator: pd.Series,
    lookback: int = CFG.divergence_lookback,
) -> Optional[str]:
    """
    Detect bullish / bearish divergence over the last `lookback` candles.
    Returns 'bullish', 'bearish', or None.
    """
    if len(close) < lookback * 2:
        return None

    window_price = close.iloc[-lookback:]
    window_osc = oscillator.iloc[-lookback:]

    price_making_lower_low = window_price.iloc[-1] < window_price.min() * 1.005
    osc_making_higher_low = window_osc.iloc[-1] > window_osc.min() * 1.005

    price_making_higher_high = window_price.iloc[-1] > window_price.max() * 0.995
    osc_making_lower_high = window_osc.iloc[-1] < window_osc.max() * 0.995

    if price_making_lower_low and osc_making_higher_low:
        return "bullish"
    if price_making_higher_high and osc_making_lower_high:
        return "bearish"
    return None


def compute_fibonacci_levels(
    swing_high: float,
    swing_low: float,
    levels: List[float] = CFG.fib_levels,
) -> Dict[str, float]:
    """Return Fibonacci retracement price levels."""
    diff = swing_high - swing_low
    return {f"fib_{int(lvl*100)}": swing_high - diff * lvl for lvl in levels}


# ---------------------------------------------------------------------------
# Master function: compute all indicators for one DataFrame
# ---------------------------------------------------------------------------

def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich an OHLCV DataFrame with all technical indicators (in-place)."""
    close = df["close"]

    df["rsi"] = compute_rsi(close)
    df["macd"], df["macd_signal"], df["macd_hist"] = compute_macd(close)
    df["bb_upper"], df["bb_mid"], df["bb_lower"] = compute_bollinger(close)
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_pct"]   = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
    df["atr"]      = compute_atr(df)
    df["atr_pct"]  = df["atr"] / close * 100

    for name, series in compute_emas(close).items():
        df[name] = series

    df["stoch_k"], df["stoch_d"] = compute_stochastic(df)
    df["volume_sma"]   = _sma(df["volume"], 20)
    df["volume_ratio"] = df["volume"] / df["volume_sma"]
    df["body"]         = (close - df["open"]).abs()
    df["range"]        = df["high"] - df["low"]
    df["body_ratio"]   = df["body"] / df["range"].replace(0, np.nan)

    logger.debug("Indicators computed: %d columns, %d rows", len(df.columns), len(df))
    return df
