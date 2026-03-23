"""
Strategy 5 – Statistical Limit Order Zones
--------------------------------------------
Analyses historical price distribution to identify high-probability
mean-reversion zones and places virtual limit orders there.
Style: quantitative, statistical entry
"""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from config import INDICATORS as IND, RISK
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)

_ZSCORE_THRESHOLD = 1.9  # z-score entry threshold
_ZSCORE_STRONG    = 2.25 # z-score for STRONG signal
_LOOKBACK         = 200  # rolling window for statistical zones


def _compute_statistical_zones(
    close: pd.Series,
    n_std: float = _ZSCORE_THRESHOLD,
    lookback: int = _LOOKBACK,
) -> Tuple[float, float, float]:
    """Return (mean, upper_zone, lower_zone) based on rolling distribution."""
    recent = close.iloc[-lookback:]
    mean = float(recent.mean())
    std = float(recent.std())
    return mean, mean + n_std * std, mean - n_std * std


class StatisticalLimitStrategy(BaseStrategy):
    name = "statistical_limits"

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        if len(df) < _LOOKBACK + 10:
            return []

        close = df["close"]
        last = df.iloc[-1]
        price = float(last["close"])
        atr = float(last["atr"])
        rsi = float(last["rsi"])
        volume = float(last["volume"])

        mean, upper_zone, lower_zone = _compute_statistical_zones(close)

        recent_std   = float(close.iloc[-_LOOKBACK:].std())
        z_score      = (price - mean) / recent_std if recent_std > 0 else 0
        avg_volume   = float(df["volume"].iloc[-IND.volume_lookback:].mean())
        volume_ratio = volume / avg_volume if avg_volume > 0 else 0

        signals: List[Signal] = []

        if z_score < -_ZSCORE_THRESHOLD and rsi < IND.rsi_oversold and volume_ratio > IND.volume_ratio_high:
            sl = price - (RISK.sl_atr_multiplier * atr)
            tp = mean
            strength = SignalStrength.STRONG if z_score < -_ZSCORE_STRONG else SignalStrength.MODERATE
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Z-score={z_score:.2f} | RSI={rsi:.1f} (oversold) | "
                    f"Volume ratio={volume_ratio:.2f} | Price at statistical low zone "
                    f"(mean={mean:.4f}, lower={lower_zone:.4f})"
                ),
            )
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | Statistical LONG | z=%.2f | RSI=%.1f | vol=%.2fx | entry=%.4f | TP=%.4f | RR=%.2f",
                    self.name, symbol, z_score, rsi, volume_ratio, price, tp, sig.rr_ratio,
                )
                signals.append(sig)

        elif z_score > _ZSCORE_THRESHOLD and rsi > IND.rsi_overbought and volume_ratio > IND.volume_ratio_high:
            sl = price + (RISK.sl_atr_multiplier * atr)
            tp = mean
            strength = SignalStrength.STRONG if z_score > _ZSCORE_STRONG else SignalStrength.MODERATE
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Z-score={z_score:.2f} | RSI={rsi:.1f} (overbought) | "
                    f"Volume ratio={volume_ratio:.2f} | Price at statistical high zone "
                    f"(mean={mean:.4f}, upper={upper_zone:.4f})"
                ),
            )
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | Statistical SHORT | z=%.2f | RSI=%.1f | vol=%.2fx | entry=%.4f | TP=%.4f | RR=%.2f",
                    self.name, symbol, z_score, rsi, volume_ratio, price, tp, sig.rr_ratio,
                )
                signals.append(sig)

        return signals
