"""
Strategy 1 – Divergence + Overbought/Oversold (OBOS)
-----------------------------------------------------
Looks for RSI divergence while price is in extreme territory.
Timeframe: 15m / 1h  |  Style: mean-reversion scalp/intraday
"""
from __future__ import annotations

from typing import List

import pandas as pd

from config import INDICATORS as IND, RISK
from core.indicators import find_divergence
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)


class DivergenceOBOSStrategy(BaseStrategy):
    name = "divergence_obos"

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        if len(df) < 30:
            return []

        last = df.iloc[-1]
        close = df["close"]
        rsi = df["rsi"]

        divergence = find_divergence(close, rsi, lookback=IND.divergence_lookback)
        if divergence is None:
            return []

        current_rsi = last["rsi"]
        atr = last["atr"]
        price = last["close"]

        # ---- Bullish setup ----
        if divergence == "bullish" and current_rsi < IND.rsi_oversold:
            sl = price - RISK.sl_atr_multiplier * atr
            tp = price + RISK.min_rr_ratio * RISK.sl_atr_multiplier * atr
            strength = (
                SignalStrength.STRONG if current_rsi < (IND.rsi_oversold - 10) else SignalStrength.MODERATE
            )
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=f"Bullish divergence | RSI={current_rsi:.1f} (oversold)",
            )
            logger.info(
                "[%s] %s | Bullish divergence signal | RSI=%.1f | RR=%.2f",
                self.name, symbol, current_rsi, sig.rr_ratio,
            )
            return [sig]

        # ---- Bearish setup ----
        if divergence == "bearish" and current_rsi > IND.rsi_overbought:
            sl = price + RISK.sl_atr_multiplier * atr
            tp = price - RISK.min_rr_ratio * RISK.sl_atr_multiplier * atr
            strength = (
                SignalStrength.STRONG if current_rsi > (IND.rsi_overbought + 10) else SignalStrength.MODERATE
            )
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=f"Bearish divergence | RSI={current_rsi:.1f} (overbought)",
            )
            logger.info(
                "[%s] %s | Bearish divergence signal | RSI=%.1f | RR=%.2f",
                self.name, symbol, current_rsi, sig.rr_ratio,
            )
            return [sig]

        return []
