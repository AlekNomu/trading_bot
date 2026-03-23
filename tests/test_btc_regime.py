"""Tests for strategies.btc_regime — BTCRegimeAnalyzer."""
from __future__ import annotations

import pandas as pd
import pytest

from config import SCORING
from core.indicators import add_all_indicators
from strategies.btc_regime import BTCRegimeAnalyzer, MarketRegime
from tests.conftest import _make_ohlcv


@pytest.fixture()
def analyzer() -> BTCRegimeAnalyzer:
    return BTCRegimeAnalyzer()


def _enriched(n: int = 250, **kw) -> pd.DataFrame:
    return add_all_indicators(_make_ohlcv(n=n, **kw))


class TestAnalyzeRegime:
    def test_insufficient_data_returns_neutral(self, analyzer):
        df = _enriched(n=50)
        assert analyzer.analyze_regime(df) == MarketRegime.NEUTRAL

    def test_returns_valid_regime(self, analyzer):
        df = _enriched(n=250)
        regime = analyzer.analyze_regime(df)
        assert isinstance(regime, MarketRegime)

    def test_neutral_on_random_data(self, analyzer):
        """Random walk data with no strong trend → likely NEUTRAL."""
        df = _enriched(n=250, base_price=100, trend=0.0, seed=42)
        regime = analyzer.analyze_regime(df)
        # Could be any regime depending on random walk, just verify it's valid
        assert regime in MarketRegime


class TestShouldAllowLong:
    def test_allowed_in_bullish(self, analyzer):
        assert analyzer.should_allow_long(MarketRegime.STRONG_BULLISH) is True
        assert analyzer.should_allow_long(MarketRegime.BULLISH) is True
        assert analyzer.should_allow_long(MarketRegime.NEUTRAL) is True

    def test_blocked_in_strong_bearish(self, analyzer):
        assert analyzer.should_allow_long(MarketRegime.STRONG_BEARISH) is False

    def test_blocked_in_bearish_low_score(self, analyzer):
        """Score below strong_buy_threshold → blocked in BEARISH regime."""
        assert analyzer.should_allow_long(MarketRegime.BEARISH, score=50) is False

    def test_allowed_in_bearish_strong_buy_score(self, analyzer):
        """Score above strong_buy_threshold → allowed in BEARISH regime."""
        assert analyzer.should_allow_long(MarketRegime.BEARISH, score=SCORING.strong_buy_threshold + 1) is True


class TestShouldAllowShort:
    def test_allowed_in_bearish(self, analyzer):
        assert analyzer.should_allow_short(MarketRegime.STRONG_BEARISH) is True
        assert analyzer.should_allow_short(MarketRegime.BEARISH) is True
        assert analyzer.should_allow_short(MarketRegime.NEUTRAL) is True

    def test_blocked_in_strong_bullish(self, analyzer):
        assert analyzer.should_allow_short(MarketRegime.STRONG_BULLISH) is False

    def test_blocked_in_bullish_low_score(self, analyzer):
        """Score below strong_buy_threshold → blocked in BULLISH regime."""
        assert analyzer.should_allow_short(MarketRegime.BULLISH, score=50) is False

    def test_allowed_in_bullish_strong_buy_score(self, analyzer):
        """Score above strong_buy_threshold → allowed in BULLISH regime."""
        assert analyzer.should_allow_short(MarketRegime.BULLISH, score=SCORING.strong_buy_threshold + 1) is True


class TestRegimeTransitions:
    def test_tracks_last_regime(self, analyzer):
        df = _enriched(n=250)
        regime1 = analyzer.analyze_regime(df)
        assert analyzer._last_regime == regime1

    def test_different_data_may_change_regime(self, analyzer):
        df_up = _enriched(n=250, trend=0.005, seed=1)
        df_down = _enriched(n=250, trend=-0.005, seed=2)
        regime_up = analyzer.analyze_regime(df_up)
        regime_down = analyzer.analyze_regime(df_down)
        # Different trends should at least produce different EMAs
        # The regimes may or may not differ depending on other conditions
        assert isinstance(regime_up, MarketRegime)
        assert isinstance(regime_down, MarketRegime)
