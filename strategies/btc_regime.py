"""BTC market regime analyzer — altcoin trade filter, not a signal generator."""
from __future__ import annotations

from enum import Enum
from typing import Optional

import pandas as pd

from config import INDICATORS as IND
from config import SCORING
from utils.logger import get_logger

logger = get_logger(__name__)

_MIN_CANDLES    = 200
_TREND_STRENGTH = 5.0   # minimum % deviation from EMA200 for strong trend
_RSI_MID        = 50    # RSI threshold separating bullish/bearish bias


class MarketRegime(Enum):
    STRONG_BULLISH = "STRONG_BULLISH"
    BULLISH        = "BULLISH"
    NEUTRAL        = "NEUTRAL"
    BEARISH        = "BEARISH"
    STRONG_BEARISH = "STRONG_BEARISH"


class BTCRegimeAnalyzer:
    """
    Classifies BTC market regime using EMA trend, RSI, MACD, and volume.
    Used to filter altcoin trade direction.
    """

    def __init__(self) -> None:
        self.name = "btc_regime"
        self._last_regime: Optional[MarketRegime] = None

    def analyze_regime(self, btc_df: pd.DataFrame) -> MarketRegime:
        if len(btc_df) < _MIN_CANDLES:
            logger.warning("[%s] Insufficient data for BTC regime analysis", self.name)
            return MarketRegime.NEUTRAL

        last  = btc_df.iloc[-1]
        price = float(last["close"])

        ema_50  = self._calculate_ema(btc_df["close"], 50)
        ema_200 = self._calculate_ema(btc_df["close"], 200)

        rsi          = float(last["rsi"])
        macd         = float(last.get("macd", 0))
        macd_signal  = float(last.get("macd_signal", 0))
        avg_volume   = float(btc_df["volume"].iloc[-IND.volume_lookback:].mean())
        volume_ratio = float(last["volume"]) / avg_volume if avg_volume > 0 else 1.0

        above_ema50        = price > ema_50
        above_ema200       = price > ema_200
        ema_bullish_cross  = ema_50 > ema_200
        trend_strength     = ((price - ema_200) / ema_200) * 100
        macd_bullish       = macd > macd_signal
        has_volume         = volume_ratio > IND.volume_ratio_high

        # STRONG_BULLISH: uptrend + RSI oversold (best long entry for altcoins)
        if (above_ema50 and above_ema200 and ema_bullish_cross
                and rsi < IND.rsi_oversold and macd_bullish
                and trend_strength > _TREND_STRENGTH and has_volume):
            regime = MarketRegime.STRONG_BULLISH

        # BULLISH: uptrend + RSI still has room to grow
        elif above_ema50 and ema_bullish_cross and rsi < _RSI_MID and volume_ratio > IND.volume_ratio_low:
            regime = MarketRegime.BULLISH

        # STRONG_BEARISH: downtrend + RSI overbought (best short entry for altcoins)
        elif (not above_ema50 and not above_ema200 and not ema_bullish_cross
              and rsi > IND.rsi_overbought and not macd_bullish
              and trend_strength < -_TREND_STRENGTH and has_volume):
            regime = MarketRegime.STRONG_BEARISH

        # BEARISH: downtrend + RSI overextended upward
        elif not above_ema50 and not ema_bullish_cross and rsi > _RSI_MID and volume_ratio > IND.volume_ratio_low:
            regime = MarketRegime.BEARISH

        else:
            regime = MarketRegime.NEUTRAL

        if regime != self._last_regime:
            logger.info(
                "[%s] BTC REGIME CHANGE: %s → %s | "
                "price=%.2f | EMA50=%.2f | EMA200=%.2f | RSI=%.1f | "
                "MACD=%.2f | trend_strength=%.2f%% | volume_ratio=%.2f",
                self.name,
                self._last_regime.value if self._last_regime else "UNKNOWN",
                regime.value, price, ema_50, ema_200, rsi, macd, trend_strength, volume_ratio,
            )
            self._last_regime = regime

        return regime

    def _calculate_ema(self, series: pd.Series, period: int) -> float:
        return float(series.ewm(span=period, adjust=False).mean().iloc[-1])

    def should_allow_long(self, regime: MarketRegime, score: int = 0) -> bool:
        if regime in {MarketRegime.STRONG_BULLISH, MarketRegime.BULLISH, MarketRegime.NEUTRAL}:
            return True
        # Allow longs in mild bearish regime only if aggregated score is STRONG_BUY
        return regime == MarketRegime.BEARISH and score > SCORING.strong_buy_threshold

    def should_allow_short(self, regime: MarketRegime, score: int = 0) -> bool:
        if regime in {MarketRegime.STRONG_BEARISH, MarketRegime.BEARISH, MarketRegime.NEUTRAL}:
            return True
        # Allow shorts in mild bullish regime only if aggregated score is STRONG_BUY
        return regime == MarketRegime.BULLISH and score > SCORING.strong_buy_threshold
