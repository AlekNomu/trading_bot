"""Abstract base class for all trading strategies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import pandas as pd

from core.models import Signal


class BaseStrategy(ABC):
    """
    Every strategy must implement `generate_signals`.
    It receives a fully-enriched OHLCV DataFrame (with indicators)
    and returns 0-N Signal objects.
    """

    name: str = "base"

    @abstractmethod
    def generate_signals(self, symbol: str, df: pd.DataFrame) -> List[Signal]:
        ...

    def __repr__(self) -> str:
        return f"<Strategy: {self.name}>"
