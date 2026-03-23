"""
Strategy 6 – Bollinger Bands Multi-Setup
-----------------------------------------
Professional Bollinger Bands strategy with 3 setups:
1. Squeeze & Breakout - Volatility expansion trading
2. Mean Reversion - Range-bound trading
3. Riding the Bands - Trend following

Timeframe: 1h / 4h
BB Configuration: 20 period, 2 std dev (standard)
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from config import INDICATORS as IND, RISK
from core.models import Side, Signal, SignalStrength
from strategies.base import BaseStrategy
from utils.logger import get_logger

logger = get_logger(__name__)


class BollingerBreakoutStrategy(BaseStrategy):
    name = "bollinger_breakout"

    SQUEEZE_THRESHOLD  = 0.02  # 2% bandwidth = tight squeeze
    TREND_SMA_PERIOD   = 50    # period for "Riding the Bands" trend filter

    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        """
        Generate signals from 3 BB setups:
        1. Squeeze & Breakout
        2. Mean Reversion
        3. Riding the Bands
        """
        if len(df) < max(100, self.TREND_SMA_PERIOD + 10):
            return []

        last = df.iloc[-1]
        prev = df.iloc[-2]

        price    = float(last["close"])
        bb_upper = float(last["bb_upper"])
        bb_mid   = float(last["bb_mid"])
        bb_lower = float(last["bb_lower"])
        atr      = float(last["atr"])
        rsi      = float(last["rsi"])
        volume   = float(last["volume"])

        avg_volume   = float(df["volume"].iloc[-IND.volume_lookback:].mean())
        volume_ratio = volume / avg_volume if avg_volume > 0 else 1.0
        has_volume   = volume_ratio > IND.volume_ratio_high

        sma_50       = float(df["close"].rolling(self.TREND_SMA_PERIOD).mean().iloc[-1])
        in_uptrend   = price > sma_50
        in_downtrend = price < sma_50
        
        signals: List[Signal] = []
        
        # === SETUP 1: SQUEEZE & BREAKOUT ===
        squeeze_signal = self._detect_squeeze_breakout(
            symbol, price, bb_upper, bb_mid, bb_lower, 
            atr, volume_ratio, has_volume, df
        )
        if squeeze_signal:
            signals.append(squeeze_signal)
        
        # === SETUP 2: MEAN REVERSION ===
        # Only in ranging markets (not strong trend)
        if not (in_uptrend and price > bb_upper) and not (in_downtrend and price < bb_lower):
            reversion_signal = self._detect_mean_reversion(
                symbol, price, bb_upper, bb_mid, bb_lower, 
                atr, rsi, last, prev
            )
            if reversion_signal:
                signals.append(reversion_signal)
        
        # === SETUP 3: RIDING THE BANDS (Trend Following) ===
        riding_signal = self._detect_riding_bands(
            symbol, price, bb_upper, bb_mid, bb_lower,
            atr, sma_50, in_uptrend, in_downtrend, last, prev
        )
        if riding_signal:
            signals.append(riding_signal)
        
        return signals
    
    def _detect_squeeze_breakout(
        self, symbol: str, price: float, bb_upper: float, bb_mid: float,
        bb_lower: float, atr: float, volume_ratio: float,
        has_volume: bool, df: pd.DataFrame
    ) -> Optional[Signal]:
        bandwidth  = (bb_upper - bb_lower) / price
        is_squeeze = bandwidth < self.SQUEEZE_THRESHOLD

        if not is_squeeze:
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]

        close_curr    = float(last["close"])
        close_prev    = float(prev["close"])
        bb_upper_prev = float(prev["bb_upper"])
        bb_lower_prev = float(prev["bb_lower"])

        # LONG: breakout above upper band with volume
        if close_curr > bb_upper and close_prev <= bb_upper_prev and has_volume:
            sl   = bb_lower
            risk = price - sl
            tp   = price + (RISK.min_rr_ratio * risk)
            
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=SignalStrength.STRONG,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"BB Squeeze Breakout LONG | bandwidth={bandwidth*100:.2f}% | "
                    f"volume={volume_ratio:.2f}x | price broke above {bb_upper:.4f}"
                ),
            )
            
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | SQUEEZE BREAKOUT LONG | BW=%.2f%% | vol=%.2fx | RR=%.2f",
                    self.name, symbol, bandwidth*100, volume_ratio, sig.rr_ratio,
                )
                return sig
        
        # SHORT: breakout below lower band with volume
        elif close_curr < bb_lower and close_prev >= bb_lower_prev and has_volume:
            sl = bb_upper
            risk = sl - price
            tp = price - (RISK.min_rr_ratio * risk)
            
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=SignalStrength.STRONG,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"BB Squeeze Breakout SHORT | bandwidth={bandwidth*100:.2f}% | "
                    f"volume={volume_ratio:.2f}x | price broke below {bb_lower:.4f}"
                ),
            )
            
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | SQUEEZE BREAKOUT SHORT | BW=%.2f%% | vol=%.2fx | RR=%.2f",
                    self.name, symbol, bandwidth*100, volume_ratio, sig.rr_ratio,
                )
                return sig
        
        return None
    
    def _detect_mean_reversion(
        self, symbol: str, price: float, bb_upper: float, bb_mid: float,
        bb_lower: float, atr: float, rsi: float, last: pd.Series, prev: pd.Series
    ) -> Optional[Signal]:
        close_curr = float(last["close"])
        close_prev = float(prev["close"])

        # LONG: price at/below lower band + RSI oversold
        if close_curr <= bb_lower and rsi < IND.rsi_oversold:
            is_bullish_candle = close_curr > float(last["open"])  # reversal candle confirmation

            sl = bb_lower - atr
            tp = bb_mid

            strength = SignalStrength.STRONG if (rsi < IND.rsi_oversold and is_bullish_candle) else SignalStrength.MODERATE
            
            sig = Signal(
                symbol=symbol,
                side=Side.LONG,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"BB Mean Reversion LONG | price={price:.4f} at lower band={bb_lower:.4f} | "
                    f"RSI={rsi:.1f} (oversold) | target=mid band {bb_mid:.4f}"
                ),
            )
            
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | MEAN REVERSION LONG | RSI=%.1f | RR=%.2f",
                    self.name, symbol, rsi, sig.rr_ratio,
                )
                return sig
        
        elif close_curr >= bb_upper and rsi > IND.rsi_overbought:
            is_bearish_candle = close_curr < float(last["open"])  # reversal candle confirmation

            sl = bb_upper + atr
            tp = bb_mid

            strength = SignalStrength.STRONG if (rsi > IND.rsi_overbought and is_bearish_candle) else SignalStrength.MODERATE
            
            sig = Signal(
                symbol=symbol,
                side=Side.SHORT,
                strategy=self.name,
                strength=strength,
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                notes=(
                    f"BB Mean Reversion SHORT | price={price:.4f} at upper band={bb_upper:.4f} | "
                    f"RSI={rsi:.1f} (overbought) | target=mid band {bb_mid:.4f}"
                ),
            )
            
            if sig.rr_ratio >= RISK.min_rr_ratio:
                logger.info(
                    "[%s] %s | MEAN REVERSION SHORT | RSI=%.1f | RR=%.2f",
                    self.name, symbol, rsi, sig.rr_ratio,
                )
                return sig
        
        return None
    
    def _detect_riding_bands(
        self, symbol: str, price: float, bb_upper: float, bb_mid: float,
        bb_lower: float, atr: float, sma_50: float,
        in_uptrend: bool, in_downtrend: bool,
        last: pd.Series, prev: pd.Series
    ) -> Optional[Signal]:
        close_curr = float(last["close"])
        close_prev = float(prev["close"])

        # LONG: Uptrend + pullback to middle or lower band
        if in_uptrend:
            touched_mid   = close_prev > bb_mid and close_curr <= bb_mid
            touched_lower = close_curr <= bb_lower
            
            if touched_mid or touched_lower:
                sl = bb_lower - atr
                tp = bb_upper  # Ride to upper band
                
                strength = SignalStrength.STRONG if touched_lower else SignalStrength.MODERATE
                
                sig = Signal(
                    symbol=symbol,
                    side=Side.LONG,
                    strategy=self.name,
                    strength=strength,
                    entry_price=price,
                    stop_loss=sl,
                    take_profit=tp,
                    notes=(
                        f"BB Riding Bands LONG | uptrend (SMA50={sma_50:.4f}) | "
                        f"pullback to {'lower' if touched_lower else 'mid'} band | "
                        f"target=upper band {bb_upper:.4f}"
                    ),
                )
                
                if sig.rr_ratio >= RISK.min_rr_ratio:
                    logger.info(
                        "[%s] %s | RIDING BANDS LONG (uptrend pullback) | RR=%.2f",
                        self.name, symbol, sig.rr_ratio,
                    )
                    return sig
        
        elif in_downtrend:
            touched_mid   = close_prev < bb_mid and close_curr >= bb_mid
            touched_upper = close_curr >= bb_upper
            
            if touched_mid or touched_upper:
                sl = bb_upper + atr
                tp = bb_lower  # Ride to lower band
                
                strength = SignalStrength.STRONG if touched_upper else SignalStrength.MODERATE
                
                sig = Signal(
                    symbol=symbol,
                    side=Side.SHORT,
                    strategy=self.name,
                    strength=strength,
                    entry_price=price,
                    stop_loss=sl,
                    take_profit=tp,
                    notes=(
                        f"BB Riding Bands SHORT | downtrend (SMA50={sma_50:.4f}) | "
                        f"rally to {'upper' if touched_upper else 'mid'} band | "
                        f"target=lower band {bb_lower:.4f}"
                    ),
                )
                
                if sig.rr_ratio >= RISK.min_rr_ratio:
                    logger.info(
                        "[%s] %s | RIDING BANDS SHORT (downtrend rally) | RR=%.2f",
                        self.name, symbol, sig.rr_ratio,
                    )
                    return sig
        
        return None
