"""
Strategy registry — single source of truth for the active strategy set.

Both ``engine.py`` and ``backtest_chart.py`` import ``create_strategies()``
from here instead of maintaining independent hardcoded lists.  Adding or
removing a strategy is a one-line change in this module.
"""
from __future__ import annotations

from typing import List

from strategies.base import BaseStrategy
from strategies.bollinger_breakout import BollingerBreakoutStrategy
from strategies.divergence_obos import DivergenceOBOSStrategy
from strategies.fib_confluence import FibConfluenceStrategy
from strategies.monday_range import MondayRangeSweepStrategy
from strategies.scanner import MultiMarketScannerStrategy
from strategies.range_trading import RangeTradingStrategy
from strategies.shrink_pullback import ShrinkPullbackStrategy
from strategies.statistical_limits import StatisticalLimitStrategy


def create_strategies() -> List[BaseStrategy]:
    """Instantiate and return all active trading strategies."""
    return [
        DivergenceOBOSStrategy(),
        MondayRangeSweepStrategy(),
        FibConfluenceStrategy(),
        MultiMarketScannerStrategy(),
        StatisticalLimitStrategy(),
        BollingerBreakoutStrategy(),
        ShrinkPullbackStrategy(),
        RangeTradingStrategy(),
    ]
