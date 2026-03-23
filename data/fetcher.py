"""
Market data layer.

Uses CCXT → Binance when available; falls back to a realistic
synthetic data generator so the entire pipeline can be tested
without API keys.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import EXCHANGE_ID, EXCHANGE_TESTNET, OHLCV_LIMIT, TIMEFRAMES
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# CCXT optional import
# ---------------------------------------------------------------------------
try:
    import ccxt  # type: ignore

    _CCXT_AVAILABLE = True
except ModuleNotFoundError:
    _CCXT_AVAILABLE = False
    logger.warning("ccxt not installed – using synthetic market data (paper mode)")


# ---------------------------------------------------------------------------
# Synthetic data generator (realistic random-walk OHLCV)
# ---------------------------------------------------------------------------

_SEED_PRICES: Dict[str, float] = {
    "BTC/USDT": 65_000.0,
    "ETH/USDT": 3_200.0,
    "SOL/USDT": 155.0,
    "BNB/USDT": 590.0,
    "AVAX/USDT": 38.0,
    "MATIC/USDT": 0.85,
    "LINK/USDT": 16.0,
    "ADA/USDT": 0.48,
}

_TIMEFRAME_MINUTES: Dict[str, int] = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440,
}


def _generate_ohlcv(
    symbol: str,
    timeframe: str,
    limit: int,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Realistic synthetic OHLCV data using geometric Brownian motion."""
    rng = np.random.default_rng(seed or hash(symbol) % (2**32))
    base_price = _SEED_PRICES.get(symbol, 100.0)
    tf_min = _TIMEFRAME_MINUTES.get(timeframe, 60)

    # Annualised vol → per-bar vol
    annual_vol = 0.80
    bar_vol = annual_vol * np.sqrt(tf_min / (525_600))
    drift = 0.0001  # tiny upward drift

    closes = [base_price]
    for _ in range(limit - 1):
        ret = drift + bar_vol * rng.standard_normal()
        closes.append(closes[-1] * np.exp(ret))

    closes = np.array(closes)
    bar_range = closes * bar_vol * 1.5
    highs = closes + rng.uniform(0.3, 1.0, limit) * bar_range
    lows = closes - rng.uniform(0.3, 1.0, limit) * bar_range
    opens = np.roll(closes, 1)
    opens[0] = base_price
    volumes = rng.uniform(50, 500, limit) * base_price

    end_ts = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start_ts = end_ts - timedelta(minutes=tf_min * limit)
    timestamps = pd.date_range(start=start_ts, periods=limit, freq=f"{tf_min}min")

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )
    df.set_index("timestamp", inplace=True)
    return df


# ---------------------------------------------------------------------------
# DataFetcher
# ---------------------------------------------------------------------------

class DataFetcher:
    """
    Thin wrapper around CCXT (Binance) that degrades gracefully to
    synthetic data if CCXT is unavailable or credentials are missing.
    """

    def __init__(self) -> None:
        self._exchange = None
        self._use_mock = True

        if _CCXT_AVAILABLE:
            try:
                exchange_cfg: dict = {
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                }
                if EXCHANGE_TESTNET:
                    exchange_cfg["apiKey"] = os.getenv("BINANCE_API_KEY", "")
                    exchange_cfg["secret"] = os.getenv("BINANCE_SECRET", "")
                # Live mode: public endpoints only, no API key needed for OHLCV
                self._exchange = getattr(ccxt, EXCHANGE_ID)(exchange_cfg)
                if EXCHANGE_TESTNET:
                    self._exchange.set_sandbox_mode(True)
                self._exchange.load_markets()
                self._use_mock = False
                mode = "testnet" if EXCHANGE_TESTNET else "live"
                logger.debug("Connected to %s via CCXT (%s)", EXCHANGE_ID, mode)
            except Exception as exc:
                logger.warning("CCXT init failed (%s) – falling back to mock data", exc)

        if self._use_mock:
            logger.info("Running in PAPER/MOCK mode – no real orders or prices")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = OHLCV_LIMIT,
    ) -> pd.DataFrame:
        """Return a DataFrame with columns: open, high, low, close, volume."""
        if self._use_mock:
            return _generate_ohlcv(symbol, timeframe, limit)

        try:
            raw = self._exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(
                raw, columns=["ts_ms", "open", "high", "low", "close", "volume"]
            )
            df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
            df.set_index("timestamp", inplace=True)
            df.drop(columns=["ts_ms"], inplace=True)
            logger.debug("Fetched %d candles for %s [%s]", len(df), symbol, timeframe)
            return df
        except Exception as exc:
            logger.error("OHLCV fetch error for %s: %s – using mock", symbol, exc)
            return _generate_ohlcv(symbol, timeframe, limit)

    def fetch_ticker(self, symbol: str) -> Dict:
        """Return lightweight ticker: last, bid, ask, volume."""
        if self._use_mock:
            price = _SEED_PRICES.get(symbol, 100.0)
            spread = price * 0.0002
            return {
                "symbol": symbol,
                "last": price,
                "bid": price - spread,
                "ask": price + spread,
                "volume": 1_500.0,
            }

        try:
            t = self._exchange.fetch_ticker(symbol)
            return {
                "symbol": symbol,
                "last": t["last"],
                "bid": t["bid"],
                "ask": t["ask"],
                "volume": t["quoteVolume"],
            }
        except Exception as exc:
            logger.error("Ticker fetch error for %s: %s", symbol, exc)
            return {}

    def fetch_all_ohlcv(
        self,
        symbols: List[str],
        timeframe: str = "1h",
        limit: int = OHLCV_LIMIT,
    ) -> Dict[str, pd.DataFrame]:
        """Batch fetch OHLCV for multiple symbols."""
        result: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            result[sym] = self.fetch_ohlcv(sym, timeframe, limit)
        logger.debug(
            "Fetched market data: %d symbols | timeframe=%s | bars=%d",
            len(symbols), timeframe, limit,
        )
        return result
