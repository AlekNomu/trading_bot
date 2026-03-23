"""
Strategy 4 – Multi-Market Altcoin Scanner
------------------------------------------
Event-driven scanner: sweeps all watchlist symbols and emits
signals whenever multiple momentum indicators align simultaneously.
Style: algorithmic scanning, event-driven
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from config import INDICATORS as IND, RISK
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)


class MultiMarketScannerStrategy(BaseStrategy):
    """
    Scores each symbol on multiple criteria and emits a signal
    when the confluence score exceeds a threshold.
    """

    name = "multi_market_scanner"
    SIGNAL_THRESHOLD = 3  # minimum score to emit a signal
    STRONG_THRESHOLD = 4  # score required for STRONG signal strength

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        if len(df) < 30:
            return []

        last = df.iloc[-1]
        prev = df.iloc[-2]
        price = float(last["close"])
        atr = float(last["atr"])
        rsi = float(last["rsi"])

        long_score = 0
        short_score = 0
        notes_long: List[str] = []
        notes_short: List[str] = []

        # --- RSI extremes ---
        if rsi < IND.rsi_oversold:
            long_score += 1
            notes_long.append(f"RSI={rsi:.1f} (oversold)")
        elif rsi > IND.rsi_overbought:
            short_score += 1
            notes_short.append(f"RSI={rsi:.1f} (overbought)")

        # --- MACD crossover ---
        if prev["macd"] < prev["macd_signal"] and last["macd"] > last["macd_signal"]:
            long_score += 1
            notes_long.append("MACD bullish cross")
        elif prev["macd"] > prev["macd_signal"] and last["macd"] < last["macd_signal"]:
            short_score += 1
            notes_short.append("MACD bearish cross")

        # --- Bollinger Band touch ---
        if price <= last["bb_lower"]:
            long_score += 1
            notes_long.append("BB lower touch")
        elif price >= last["bb_upper"]:
            short_score += 1
            notes_short.append("BB upper touch")

        # --- Volume spike ---
        if last["volume_ratio"] > IND.volume_ratio_spike:
            # Volume amplifies existing bias
            if long_score > short_score:
                long_score += 1
                notes_long.append(f"Volume spike x{last['volume_ratio']:.1f}")
            elif short_score > long_score:
                short_score += 1
                notes_short.append(f"Volume spike x{last['volume_ratio']:.1f}")

        # --- EMA stack trend filter ---
        ema_9 = last.get("ema_9", price)
        ema_20 = last.get("ema_20", price)
        ema_50 = last.get("ema_50", price)
        if ema_9 > ema_20 > ema_50:
            long_score += 1
            notes_long.append("EMA bullish stack")
        elif ema_9 < ema_20 < ema_50:
            short_score += 1
            notes_short.append("EMA bearish stack")

        signals: List[Signal] = []

        if long_score >= self.SIGNAL_THRESHOLD:
            sl = price - RISK.sl_atr_multiplier * atr
            tp = price + RISK.min_rr_ratio * RISK.sl_atr_multiplier * atr
            strength = SignalStrength.STRONG if long_score >= self.STRONG_THRESHOLD else SignalStrength.MODERATE
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=f"Score={long_score}/5 | " + " | ".join(notes_long),
            )
            logger.info(
                "[%s] %s | LONG score=%d | %s | RR=%.2f",
                self.name, symbol, long_score, ", ".join(notes_long), sig.rr_ratio,
            )
            signals.append(sig)

        elif short_score >= self.SIGNAL_THRESHOLD:
            sl = price + RISK.sl_atr_multiplier * atr
            tp = price - RISK.min_rr_ratio * RISK.sl_atr_multiplier * atr
            strength = SignalStrength.STRONG if short_score >= self.STRONG_THRESHOLD else SignalStrength.MODERATE
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=f"Score={short_score}/5 | " + " | ".join(notes_short),
            )
            logger.info(
                "[%s] %s | SHORT score=%d | %s | RR=%.2f",
                self.name, symbol, short_score, ", ".join(notes_short), sig.rr_ratio,
            )
            signals.append(sig)

        return signals
