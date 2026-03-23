"""Tests for data.fetcher — DataFetcher with mocked exchange."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.fetcher import DataFetcher, _generate_ohlcv


class TestSyntheticDataGenerator:
    def test_correct_shape(self):
        df = _generate_ohlcv("BTC/USDT", "1h", 100)
        assert len(df) == 100
        assert set(df.columns) == {"open", "high", "low", "close", "volume"}

    def test_ohlc_consistency(self):
        df = _generate_ohlcv("ETH/USDT", "1h", 200, seed=42)
        assert (df["high"] >= df["low"]).all()
        assert (df["high"] >= df["close"]).all()
        assert (df["low"] <= df["close"]).all()

    def test_deterministic_with_seed(self):
        df1 = _generate_ohlcv("BTC/USDT", "1h", 50, seed=123)
        df2 = _generate_ohlcv("BTC/USDT", "1h", 50, seed=123)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = _generate_ohlcv("BTC/USDT", "1h", 50, seed=1)
        df2 = _generate_ohlcv("BTC/USDT", "1h", 50, seed=2)
        assert not df1["close"].equals(df2["close"])

    def test_volume_positive(self):
        df = _generate_ohlcv("SOL/USDT", "1h", 100)
        assert (df["volume"] > 0).all()

    def test_utc_index(self):
        df = _generate_ohlcv("BTC/USDT", "1h", 50)
        assert df.index.tzinfo is not None


class TestDataFetcherMockMode:
    def test_mock_mode_by_default(self):
        """Without CCXT, fetcher uses mock mode."""
        with patch("data.fetcher._CCXT_AVAILABLE", False):
            fetcher = DataFetcher()
            assert fetcher._use_mock is True

    def test_fetch_ohlcv_returns_dataframe(self):
        with patch("data.fetcher._CCXT_AVAILABLE", False):
            fetcher = DataFetcher()
            df = fetcher.fetch_ohlcv("BTC/USDT", "1h", 100)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 100

    def test_fetch_all_ohlcv(self):
        with patch("data.fetcher._CCXT_AVAILABLE", False):
            fetcher = DataFetcher()
            result = fetcher.fetch_all_ohlcv(["BTC/USDT", "ETH/USDT"], "1h", 50)
            assert "BTC/USDT" in result
            assert "ETH/USDT" in result
            assert len(result["BTC/USDT"]) == 50

    def test_fetch_ticker_mock(self):
        with patch("data.fetcher._CCXT_AVAILABLE", False):
            fetcher = DataFetcher()
            ticker = fetcher.fetch_ticker("BTC/USDT")
            assert "last" in ticker
            assert "bid" in ticker
            assert "ask" in ticker
            assert ticker["last"] > 0


class TestDataFetcherWithExchange:
    def test_ccxt_ohlcv_success(self):
        """When CCXT succeeds, real data is returned."""
        mock_exchange = MagicMock()
        mock_exchange.fetch_ohlcv.return_value = [
            [1704067200000, 100.0, 105.0, 95.0, 102.0, 1000.0],
            [1704070800000, 102.0, 108.0, 99.0, 106.0, 1200.0],
        ]

        with patch("data.fetcher._CCXT_AVAILABLE", True):
            fetcher = DataFetcher()
            fetcher._use_mock = False
            fetcher._exchange = mock_exchange

            df = fetcher.fetch_ohlcv("BTC/USDT", "1h", 2)
            assert len(df) == 2
            assert df["close"].iloc[0] == 102.0

    def test_ccxt_ohlcv_fallback_on_error(self):
        """When CCXT raises, falls back to synthetic data."""
        mock_exchange = MagicMock()
        mock_exchange.fetch_ohlcv.side_effect = Exception("API down")

        with patch("data.fetcher._CCXT_AVAILABLE", True):
            fetcher = DataFetcher()
            fetcher._use_mock = False
            fetcher._exchange = mock_exchange

            df = fetcher.fetch_ohlcv("BTC/USDT", "1h", 50)
            assert len(df) == 50  # Fell back to synthetic

    def test_ccxt_ticker_success(self):
        mock_exchange = MagicMock()
        mock_exchange.fetch_ticker.return_value = {
            "last": 65000.0, "bid": 64999.0, "ask": 65001.0, "quoteVolume": 5000.0,
        }

        with patch("data.fetcher._CCXT_AVAILABLE", True):
            fetcher = DataFetcher()
            fetcher._use_mock = False
            fetcher._exchange = mock_exchange

            ticker = fetcher.fetch_ticker("BTC/USDT")
            assert ticker["last"] == 65000.0

    def test_ccxt_ticker_fallback_on_error(self):
        mock_exchange = MagicMock()
        mock_exchange.fetch_ticker.side_effect = Exception("timeout")

        with patch("data.fetcher._CCXT_AVAILABLE", True):
            fetcher = DataFetcher()
            fetcher._use_mock = False
            fetcher._exchange = mock_exchange

            ticker = fetcher.fetch_ticker("BTC/USDT")
            assert ticker == {}
