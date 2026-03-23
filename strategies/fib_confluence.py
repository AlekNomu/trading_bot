"""
Strategy 3 – Technical Confluence (RSI Divergence + Fibonacci + Structure)
---------------------------------------------------------------------------
Requires alignment of:
  • RSI divergence
  • Price at a key Fibonacci retracement level (38.2 / 61.8)
  • Market structure (higher-high / lower-low context)
Style: swing/intraday, confirmation-based entry
"""
from __future__ import annotations

from typing import List

import pandas as pd

from config import RISK
from core.indicators import compute_fibonacci_levels, find_divergence
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)

_KEY_FIBS         = {0.382, 0.5, 0.618}  # levels we care about
_FIB_PROXIMITY_PCT = 0.5                  # must be within 0.5% of a key level
_ATR_SL_MULTIPLIER = 0.3                  # SL distance beyond swing extreme
_TREND_LOOKBACK    = 20                   # candles back to confirm trend direction


class FibConfluenceStrategy(BaseStrategy):
    name = "fib_confluence"

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        if len(df) < 50:
            return []

        close = df["close"]
        rsi = df["rsi"]
        last = df.iloc[-1]
        price = float(last["close"])
        atr = float(last["atr"])

        lookback   = df.iloc[-50:]
        swing_high = float(lookback["high"].max())
        swing_low  = float(lookback["low"].min())

        fib_levels = compute_fibonacci_levels(swing_high, swing_low)
        divergence = find_divergence(close, rsi)

        if divergence is None:
            return []

        nearest_fib_key, nearest_fib_price = min(
            fib_levels.items(), key=lambda kv: abs(kv[1] - price)
        )
        fib_pct = int(nearest_fib_key.replace("fib_", "")) / 100
        distance_pct = abs(price - nearest_fib_price) / price * 100

        if fib_pct not in _KEY_FIBS or distance_pct > _FIB_PROXIMITY_PCT:
            return []

        current_rsi = float(last["rsi"])
        signals: List[Signal] = []

        if divergence == "bullish":
            trend_ok = close.iloc[-_TREND_LOOKBACK] > close.iloc[-1]  # price came down
            if not trend_ok:
                return []
            sl = swing_low - atr * _ATR_SL_MULTIPLIER
            tp = swing_high
            strength = SignalStrength.STRONG if fib_pct in {0.618, 0.5} else SignalStrength.MODERATE
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Bullish divergence at Fib {fib_pct:.3f} ({nearest_fib_price:.4f}) | "
                    f"RSI={current_rsi:.1f}"
                ),
            )
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | Confluence LONG | Fib=%.3f | RSI=%.1f | RR=%.2f",
                    self.name, symbol, fib_pct, current_rsi, sig.rr_ratio,
                )
                signals.append(sig)

        elif divergence == "bearish":
            trend_ok = close.iloc[-_TREND_LOOKBACK] < close.iloc[-1]  # price came up
            if not trend_ok:
                return []
            sl = swing_high + atr * _ATR_SL_MULTIPLIER
            tp = swing_low
            strength = SignalStrength.STRONG if fib_pct in {0.382, 0.5} else SignalStrength.MODERATE
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Bearish divergence at Fib {fib_pct:.3f} ({nearest_fib_price:.4f}) | "
                    f"RSI={current_rsi:.1f}"
                ),
            )
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | Confluence SHORT | Fib=%.3f | RSI=%.1f | RR=%.2f",
                    self.name, symbol, fib_pct, current_rsi, sig.rr_ratio,
                )
                signals.append(sig)

        return signals
