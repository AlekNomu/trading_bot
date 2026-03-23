"""
Strategy 2 – Monday Range Sweep (SMC / ICT)
--------------------------------------------
Identifies Monday's high & low as key liquidity pools.
Waits for a sweep (stop hunt) beyond those levels, then
enters in the opposite direction (contra-sweep move).
Timeframe: 1h / 4h  |  Style: liquidity sweep, ICT
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd

from config import RISK
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)

_ATR_TOLERANCE     = 0.3   # allows slight overshoot beyond Monday level
_ATR_SL_MULTIPLIER = 0.5   # SL distance beyond sweep wick


def _get_monday_range(df: pd.DataFrame) -> Optional[Tuple[float, float]]:
    """Return (monday_high, monday_low) from the most recent Monday in df."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    mondays = df[df.index.dayofweek == 0]
    if mondays.empty:
        return None
    last_monday = mondays.index[-1].date()
    monday_df = df[df.index.date == last_monday]
    if monday_df.empty:
        return None
    return float(monday_df["high"].max()), float(monday_df["low"].min())


class MondayRangeSweepStrategy(BaseStrategy):
    name = "monday_range_sweep"

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        result = _get_monday_range(df)
        if result is None:
            return []

        monday_high, monday_low = result
        last = df.iloc[-1]
        prev = df.iloc[-2]
        price = float(last["close"])
        atr = float(last["atr"])

        tolerance = atr * _ATR_TOLERANCE

        signals: List[Signal] = []

        # ---- Bullish: sweep of Monday Low → long reversal ----
        if prev["low"] < monday_low - tolerance and price > monday_low:
            sl = prev["low"] - atr * _ATR_SL_MULTIPLIER
            tp = monday_high                        # target: sweep of Monday High
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=SignalStrength.STRONG,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Monday Low swept at {monday_low:.4f} | "
                    f"Target Monday High {monday_high:.4f}"
                ),
            )
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | Monday Low sweep detected | low=%.4f | RR=%.2f",
                    self.name, symbol, monday_low, sig.rr_ratio,
                )
                signals.append(sig)

        # ---- Bearish: sweep of Monday High → short reversal ----
        elif prev["high"] > monday_high + tolerance and price < monday_high:
            sl = prev["high"] + atr * _ATR_SL_MULTIPLIER
            tp = monday_low
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=SignalStrength.STRONG,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Monday High swept at {monday_high:.4f} | "
                    f"Target Monday Low {monday_low:.4f}"
                ),
            )
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | Monday High sweep detected | high=%.4f | RR=%.2f",
                    self.name, symbol, monday_high, sig.rr_ratio,
                )
                signals.append(sig)

        return signals
