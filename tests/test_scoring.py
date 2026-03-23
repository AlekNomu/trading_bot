"""Tests for core.scoring — ScoreAggregator."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core.models import Side, SignalStrength
from core.scoring import ScoreAggregator
from tests.conftest import make_signal


@pytest.fixture()
def scorer() -> ScoreAggregator:
    return ScoreAggregator()


class TestDirectionConflict:
    def test_conflict_skips_symbol(self, scorer):
        signals = [
            make_signal(symbol="ETH/USDT", side=Side.LONG, strategy="s1", strength=SignalStrength.STRONG),
            make_signal(symbol="ETH/USDT", side=Side.SHORT, strategy="s2", strength=SignalStrength.STRONG),
        ]
        results = scorer.aggregate(signals)
        assert len(results) == 0


class TestDeduplication:
    def test_same_strategy_keeps_strongest(self, scorer):
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.WEAK),
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.MODERATE),
        ]
        results = scorer.aggregate(signals)
        assert len(results) == 1
        strats = results[0].contributing_strategies
        assert "s1" in strats and "s2" in strats


class TestMinStrategyCount:
    def test_single_strategy_never_triggers(self, scorer):
        signals = [make_signal(strategy="s1", strength=SignalStrength.STRONG)]
        results = scorer.aggregate(signals)
        assert len(results) == 0


class TestScoreCap:
    def test_score_capped_at_100(self, scorer):
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
            make_signal(strategy="s3", strength=SignalStrength.STRONG),
        ]
        results = scorer.aggregate(signals)
        assert results[0].total_score <= 100


class TestWeekendPenalty:
    def test_weekend_halves_score(self, scorer):
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
        ]
        # 2025-01-04 is a Saturday
        saturday = datetime(2025, 1, 4, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=saturday)
        # 80 * 0.5 = 40, which is below buy_threshold (60) → no result
        assert len(results) == 0

    def test_weekend_flag_set(self, scorer):
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
            make_signal(strategy="s3", strength=SignalStrength.STRONG),
        ]
        saturday = datetime(2025, 1, 4, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=saturday)
        # 100 * 0.5 = 50 → still below threshold
        assert len(results) == 0


class TestUSSessionBoost:
    def test_us_session_boosts_score(self, scorer):
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.MODERATE),
        ]
        # 2025-01-06 Monday at 14:00 UTC = 09:00 ET (before market open)
        before_open = datetime(2025, 1, 6, 14, 0, tzinfo=timezone.utc)
        results_before = scorer.aggregate(signals, as_of=before_open)

        # 2025-01-06 Monday at 15:00 UTC = 10:00 ET (during market hours)
        during = datetime(2025, 1, 6, 15, 0, tzinfo=timezone.utc)
        results_during = scorer.aggregate(signals, as_of=during)

        # Base score = 40 + 30 = 70
        # Before: 70 (no boost) → BUY
        # During: 70 * 1.2 = 84 → STRONG BUY
        assert len(results_before) == 1
        assert len(results_during) == 1
        assert results_during[0].total_score > results_before[0].total_score
        assert results_during[0].us_session_boost_applied is True
        assert results_before[0].us_session_boost_applied is False

    def test_us_session_not_on_weekend(self, scorer):
        """Weekend penalty takes precedence over US session boost."""
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
            make_signal(strategy="s3", strength=SignalStrength.STRONG),
        ]
        # Saturday at what would be US market hours
        saturday_market = datetime(2025, 1, 4, 15, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=saturday_market)
        # 100 * 0.5 = 50 → below threshold
        assert len(results) == 0

    def test_us_session_capped_at_100(self, scorer):
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
            make_signal(strategy="s3", strength=SignalStrength.STRONG),
        ]
        # During US session
        during = datetime(2025, 1, 6, 16, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=during)
        assert results[0].total_score <= 100


class TestThresholds:
    def test_below_buy_threshold_excluded(self, scorer):
        # 2× MODERATE = 60, threshold is >60 → no trade
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.MODERATE),
            make_signal(strategy="s2", strength=SignalStrength.MODERATE),
        ]
        weekday = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=weekday)
        assert len(results) == 0

    def test_above_buy_threshold_included(self, scorer):
        # STRONG + MODERATE = 70 > 60
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.MODERATE),
        ]
        weekday = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=weekday)
        assert len(results) == 1
        assert results[0].total_score == 70

    def test_strong_buy_threshold(self, scorer):
        # 2× STRONG = 80, STRONG BUY threshold is >80 → still MODERATE label
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
        ]
        weekday = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=weekday)
        assert len(results) == 1
        assert results[0].total_score == 80
        # 80 is not > 80, so still MODERATE
        assert results[0].best_signal.strength == SignalStrength.MODERATE

    def test_strong_buy_above_80(self, scorer):
        # 3 strategies → 40+40+30 = 100 (capped), > 80 → STRONG
        signals = [
            make_signal(strategy="s1", strength=SignalStrength.STRONG),
            make_signal(strategy="s2", strength=SignalStrength.STRONG),
            make_signal(strategy="s3", strength=SignalStrength.MODERATE),
        ]
        weekday = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=weekday)
        assert results[0].best_signal.strength == SignalStrength.STRONG


class TestSorting:
    def test_results_sorted_by_score_desc(self, scorer):
        signals = [
            make_signal(symbol="A/USDT", strategy="s1", strength=SignalStrength.STRONG),
            make_signal(symbol="A/USDT", strategy="s2", strength=SignalStrength.MODERATE),
            make_signal(symbol="B/USDT", strategy="s1", strength=SignalStrength.STRONG),
            make_signal(symbol="B/USDT", strategy="s2", strength=SignalStrength.STRONG),
        ]
        weekday = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=weekday)
        scores = [r.total_score for r in results]
        assert scores == sorted(scores, reverse=True)


class TestMultipleSymbols:
    def test_independent_scoring(self, scorer):
        signals = [
            make_signal(symbol="A/USDT", strategy="s1", strength=SignalStrength.STRONG),
            make_signal(symbol="A/USDT", strategy="s2", strength=SignalStrength.MODERATE),
            make_signal(symbol="B/USDT", strategy="s1", strength=SignalStrength.STRONG),
            make_signal(symbol="B/USDT", strategy="s2", strength=SignalStrength.STRONG),
        ]
        weekday = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
        results = scorer.aggregate(signals, as_of=weekday)
        symbols = {r.symbol for r in results}
        assert "A/USDT" in symbols
        assert "B/USDT" in symbols
