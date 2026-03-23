"""
Strategy 8 – Range Trading (BTC & ETH only)
--------------------------------------------
Detects sideways / consolidating markets and trades the bounce between
Bollinger Band support (lower band) and resistance (upper band).

Range confirmation requires:
  - Narrow BB width (low volatility)
  - EMA20 ≈ EMA50 (no strong trend)
  - Recent price history touching both upper and lower zones

Only enabled for large-cap pairs (BTC/USDT, ETH/USDT) where ranges
are more reliable.  Altcoins are excluded — their ranges break too
easily due to lower liquidity.

Timeframe: 1h  |  Style: mean-reversion within a confirmed range
"""
from __future__ import annotations

from typing import List

import pandas as pd

from config import INDICATORS as IND, RISK
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)

# --- Strategy-specific constants -------------------------------------------
ALLOWED_SYMBOLS = {"BTC/USDT", "ETH/USDT"}
MIN_CANDLES = 250

# Range detection
BB_WIDTH_MAX = 0.06          # Max 6% bandwidth to qualify as "ranging"
EMA_CONVERGENCE_PCT = 2.0    # EMA20 and EMA50 within 2% → no trend
RANGE_LOOKBACK = 120         # 5 days on 1h — enough to see repeated swings
MIN_TOUCHES = 2              # Min times price must have visited each zone
TOUCH_ZONE_PCT = 0.15        # bb_pct < 0.15 = lower zone, > 0.85 = upper zone

# Entry zones
BB_PCT_LONG = 0.10           # Buy when bb_pct < 10% (near lower band)
BB_PCT_SHORT = 0.90          # Sell when bb_pct > 90% (near upper band)

# Oscillator confirmation thresholds (Stochastic only — RSI uses IND.rsi_*)
STOCH_OVERSOLD = 25
STOCH_OVERBOUGHT = 75


class RangeTradingStrategy(BaseStrategy):
    """Range-bound mean-reversion on BTC and ETH using Bollinger Bands."""

    name = "range_trading"

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        if symbol not in ALLOWED_SYMBOLS:
            return []

        if len(df) < MIN_CANDLES:
            return []

        last = df.iloc[-1]
        price = float(last["close"])
        bb_upper = float(last["bb_upper"])
        bb_lower = float(last["bb_lower"])
        bb_mid = float(last["bb_mid"])
        bb_width = float(last["bb_width"])
        bb_pct = float(last["bb_pct"])
        atr = float(last["atr"])
        rsi = float(last["rsi"])
        stoch_k = float(last["stoch_k"])
        ema_20 = float(last["ema_20"])
        ema_50 = float(last["ema_50"])

        # --- Range detection --------------------------------------------------
        if bb_width > BB_WIDTH_MAX:
            return []

        # EMA convergence: no strong trend
        ema_diff_pct = abs(ema_20 - ema_50) / ema_50 * 100
        if ema_diff_pct > EMA_CONVERGENCE_PCT:
            return []

        # Confirm range: price must have touched both zones recently
        recent_bb_pct = df["bb_pct"].iloc[-RANGE_LOOKBACK:]
        lower_touches = int((recent_bb_pct < TOUCH_ZONE_PCT).sum())
        upper_touches = int((recent_bb_pct > (1 - TOUCH_ZONE_PCT)).sum())

        if lower_touches < MIN_TOUCHES or upper_touches < MIN_TOUCHES:
            return []

        # --- Long: price near lower band (support) ---------------------------
        if bb_pct < BB_PCT_LONG:
            sl = bb_lower - atr
            tp = bb_upper

            if tp <= price or price <= sl:
                return []

            strength = self._long_strength(rsi, stoch_k)
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Range LONG | bb_pct={bb_pct:.2f}"
                    f" | RSI={rsi:.1f} | StochK={stoch_k:.1f}"
                    f" | bb_width={bb_width:.3f}"
                ),
            )

            if sig.rr_ratio < RISK.min_rr_ratio:
                return []

            logger.info(
                "[%s] %s | LONG at support | bb_pct=%.2f | RSI=%.1f | RR=%.2f",
                self.name, symbol, bb_pct, rsi, sig.rr_ratio,
            )
            return [sig]

        # --- Short: price near upper band (resistance) ------------------------
        if bb_pct > BB_PCT_SHORT:
            sl = bb_upper + atr
            tp = bb_lower

            if tp >= price or price >= sl:
                return []

            strength = self._short_strength(rsi, stoch_k)
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"Range SHORT | bb_pct={bb_pct:.2f}"
                    f" | RSI={rsi:.1f} | StochK={stoch_k:.1f}"
                    f" | bb_width={bb_width:.3f}"
                ),
            )

            if sig.rr_ratio < RISK.min_rr_ratio:
                return []

            logger.info(
                "[%s] %s | SHORT at resistance | bb_pct=%.2f | RSI=%.1f | RR=%.2f",
                self.name, symbol, bb_pct, rsi, sig.rr_ratio,
            )
            return [sig]

        return []

    # --- Strength helpers -----------------------------------------------------

    @staticmethod
    def _long_strength(rsi: float, stoch_k: float) -> SignalStrength:
        """RSI + Stochastic both oversold → STRONG; one → MODERATE; neither → WEAK."""
        rsi_ok = rsi < IND.rsi_oversold
        stoch_ok = stoch_k < STOCH_OVERSOLD
        if rsi_ok and stoch_ok:
            return SignalStrength.STRONG
        if rsi_ok or stoch_ok:
            return SignalStrength.MODERATE
        return SignalStrength.WEAK

    @staticmethod
    def _short_strength(rsi: float, stoch_k: float) -> SignalStrength:
        """RSI + Stochastic both overbought → STRONG; one → MODERATE; neither → WEAK."""
        rsi_ok = rsi > IND.rsi_overbought
        stoch_ok = stoch_k > STOCH_OVERBOUGHT
        if rsi_ok and stoch_ok:
            return SignalStrength.STRONG
        if rsi_ok or stoch_ok:
            return SignalStrength.MODERATE
        return SignalStrength.WEAK
