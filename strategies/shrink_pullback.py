"""
Strategy 7 – Shrink Volume Pullback
------------------------------------
Detects low-volume pullbacks to key EMA supports during an established
uptrend or downtrend.  The declining volume on the retracement signals
that the counter-move lacks conviction, making the pullback a
continuation entry.

EMA200 acts as a macro trend filter: longs only when price is above
EMA200, shorts only when price is below.

Timeframe: 1h  |  Style: trend continuation
"""
from __future__ import annotations

from typing import List

import pandas as pd

from config import INDICATORS as IND, RISK
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)

# --- Strategy-specific constants ----------------------------------------
MIN_CANDLES = 210
# Volume must be below this fraction of the 20-period SMA to qualify
VOLUME_SHRINK_RATIO = 0.70
# Maximum allowed distance (%) from EMA to count as "pullback to support"
EMA_PROXIMITY_PCT = 1.0
# How many recent candles to check for declining volume
VOLUME_LOOKBACK = 5


class ShrinkPullbackStrategy(BaseStrategy):
    """Trend-continuation entries on low-volume pullbacks to EMA support."""

    name = "shrink_pullback"

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        if len(df) < MIN_CANDLES:
            return []

        last = df.iloc[-1]
        price = float(last["close"])
        atr = float(last["atr"])

        ema_20 = float(last["ema_20"])
        ema_50 = float(last["ema_50"])
        ema_200 = float(last["ema_200"])

        volume_ratio = float(last["volume_ratio"])

        # --- Volume shrink confirmation -----------------------------------
        if volume_ratio > VOLUME_SHRINK_RATIO:
            return []

        # Declining volume over the lookback window strengthens the signal
        recent_vols = df["volume"].iloc[-VOLUME_LOOKBACK:]
        declining = all(
            recent_vols.iloc[i] <= recent_vols.iloc[i - 1]
            for i in range(1, len(recent_vols))
        )

        # --- Bullish setup: uptrend + pullback to EMA50/EMA200 support -----
        rsi = float(last["rsi"])
        bullish_trend = ema_20 > ema_50 and price > ema_200
        near_ema50_long = 0 <= (price - ema_50) / ema_50 * 100 <= EMA_PROXIMITY_PCT
        near_ema200_long = 0 <= (price - ema_200) / ema_200 * 100 <= EMA_PROXIMITY_PCT

        if bullish_trend and declining and rsi < IND.rsi_overbought and (near_ema50_long or near_ema200_long):
            sl = price - RISK.sl_atr_multiplier * atr
            tp = price + RISK.min_rr_ratio * RISK.sl_atr_multiplier * atr

            anchor = "EMA200" if near_ema200_long else "EMA50"
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=SignalStrength.STRONG,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Shrink pullback LONG | {anchor} support"
                    f" | vol_ratio={volume_ratio:.2f}"
                    f" | declining={declining}"
                ),
            )
            logger.info(
                "[%s] %s | LONG pullback to %s | vol_ratio=%.2f | RR=%.2f",
                self.name, symbol, anchor, volume_ratio, sig.rr_ratio,
            )
            return [sig]

        # --- Bearish setup: downtrend + pullback to EMA50/EMA200 resistance
        bearish_trend = ema_20 < ema_50 and price < ema_200
        near_ema50_short = 0 <= (ema_50 - price) / ema_50 * 100 <= EMA_PROXIMITY_PCT
        near_ema200_short = 0 <= (ema_200 - price) / ema_200 * 100 <= EMA_PROXIMITY_PCT

        if bearish_trend and declining and rsi > IND.rsi_oversold and (near_ema50_short or near_ema200_short):
            sl = price + RISK.sl_atr_multiplier * atr
            tp = price - RISK.min_rr_ratio * RISK.sl_atr_multiplier * atr

            anchor = "EMA200" if near_ema200_short else "EMA50"
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=SignalStrength.STRONG,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Shrink pullback SHORT | {anchor} resistance"
                    f" | vol_ratio={volume_ratio:.2f}"
                    f" | declining={declining}"
                ),
            )
            logger.info(
                "[%s] %s | SHORT pullback to %s | vol_ratio=%.2f | RR=%.2f",
                self.name, symbol, anchor, volume_ratio, sig.rr_ratio,
            )
            return [sig]

        return []
