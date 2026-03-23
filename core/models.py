"""
Shared data models used across the bot.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class SignalStrength(str, Enum):
    WEAK = "WEAK"
    MODERATE = "MODERATE"
    STRONG = "STRONG"


class TradeStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


@dataclass
class Signal:
    """A raw trading signal emitted by a strategy."""
    symbol: str
    side: Side
    strategy: str
    strength: SignalStrength
    entry_price: float
    stop_loss: float
    take_profit: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str = ""

    @property
    def risk_distance(self) -> float:
        if self.side == Side.LONG:
            return self.entry_price - self.stop_loss
        return self.stop_loss - self.entry_price

    @property
    def reward_distance(self) -> float:
        if self.side == Side.LONG:
            return self.take_profit - self.entry_price
        return self.entry_price - self.take_profit

    @property
    def rr_ratio(self) -> float:
        if self.risk_distance == 0:
            return 0.0
        return round(self.reward_distance / self.risk_distance, 2)


@dataclass
class Trade:
    """A position derived from a Signal after risk sizing."""
    id: str
    signal: Signal
    quantity: float           # In base asset units (initial quantity)
    notional: float           # In USDT (initial notional)
    risk_amount: float        # Max USDT at risk
    status: TradeStatus = TradeStatus.PENDING
    open_price: Optional[float] = None
    close_price: Optional[float] = None
    opened_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    trailing_stop: Optional[float] = None
    tp1_price: Optional[float] = None
    tp2_price: Optional[float] = None
    tp3_price: Optional[float] = None
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    remaining_quantity: Optional[float] = None
    remaining_notional: Optional[float] = None
    breakeven_moved: bool = False
    realized_pnl: float = 0.0          # accumulated PnL from partial TP exits

    @property
    def is_open(self) -> bool:
        return self.status == TradeStatus.OPEN

    def update_pnl(self, current_price: float) -> None:
        if self.open_price is None:
            return

        qty = self.remaining_quantity if self.remaining_quantity is not None else self.quantity
        if self.signal.side == Side.LONG:
            unrealized = (current_price - self.open_price) * qty
        else:
            unrealized = (self.open_price - current_price) * qty

        self.pnl = self.realized_pnl + unrealized

        if self.notional > 0:
            self.pnl_pct = (self.pnl / self.notional) * 100


@dataclass
class AccountState:
    """Snapshot of the simulated account."""
    equity: float
    free_margin: float
    used_margin: float
    open_trades: int
    daily_pnl: float
    daily_pnl_pct: float
    total_pnl: float
    consecutive_losses: int
    win_rate: float
