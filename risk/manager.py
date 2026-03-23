"""
Risk management engine.

Responsibilities:
  - Gate checks (_passes_risk_gates): halted state, effective position limit
    (max_open_positions - daily_losses), duplicate positions, R:R, signal
    strength, total exposure cap.
  - Position sizing: risk-based fractional sizing capped at remaining exposure
    budget (used_margin uses remaining_notional to reflect partial TPs).
  - Trade lifecycle: open_trade / update_trade / close_trade; every state
    change is persisted to TradeStore.
  - State recovery: _restore_state() reloads full history from TradeStore on
    startup so equity, win/loss counters and daily stats survive restarts.

Win classification: a trade is a win if pnl > 0 OR tp1_hit (break-even close
after TP1 still counts as a win). Use _is_win(trade) everywhere.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Dict, List, Optional

from config import RISK
from core.models import AccountState, Side, Signal, SignalStrength, Trade, TradeStatus
from persistence.trade_store import TradeStore
from utils.logger import get_logger

logger = get_logger(__name__)


class RiskManager:
    """
    Stateful risk controller that tracks the simulated account and
    decides whether / how much to trade.
    """

    def __init__(self, store: TradeStore) -> None:
        self._store = store
        self._daily_date: date = datetime.now(timezone.utc).date()
        self._halted: bool = False

        self._restore_state()

        logger.info(
            "RiskManager ready | equity=%.2f USDT | open=%d | closed=%d | "
            "wins=%d | losses=%d | max_risk_per_trade=%.1f%%",
            self._equity, len(self._open_trades), len(self._closed_trades),
            self._wins, self._losses, RISK.max_risk_per_trade_pct,
        )

    def _restore_state(self) -> None:
        """Rebuild in-memory state from the persistent store."""
        self._closed_trades = self._store.load_closed_trades()
        self._open_trades   = {t.id: t for t in self._store.load_open_trades()}

        # Wins / losses from full history
        self._wins   = sum(1 for t in self._closed_trades if self._is_win(t))
        self._losses = sum(1 for t in self._closed_trades if not self._is_win(t))

        # Consecutive losses: walk backward until a win
        self._consecutive_losses = 0
        for t in reversed(self._closed_trades):
            if self._is_win(t):
                break
            self._consecutive_losses += 1

        # Daily losses: only today
        today = self._daily_date
        self._daily_losses = sum(
            1 for t in self._closed_trades
            if not self._is_win(t) and t.closed_at is not None
            and t.closed_at.date() == today
        )

        # Equity: last recorded snapshot, else initial capital
        last_equity = self._store.load_last_equity()
        self._equity = last_equity if last_equity is not None else RISK.initial_capital

        # Daily tracking resets from the recovered equity baseline
        self._daily_start_equity = self._equity
        self._daily_pnl: float = 0.0

    # ------------------------------------------------------------------
    # Account state
    # ------------------------------------------------------------------

    @property
    def equity(self) -> float:
        return self._equity

    @property
    def used_margin(self) -> float:
        return sum(
            (t.remaining_notional if t.remaining_notional is not None else t.notional)
            for t in self._open_trades.values()
        )

    @property
    def free_margin(self) -> float:
        return self._equity - self.used_margin

    @property
    def open_trades(self) -> Dict[str, Trade]:
        return self._open_trades

    @property
    def can_open_position(self) -> bool:
        """True when there is capacity for at least one new position."""
        effective_max = max(0, RISK.max_open_positions - self._daily_losses)
        return len(self._open_trades) < effective_max

    def get_account_state(self) -> AccountState:
        total_pnl = sum(t.pnl for t in self._closed_trades)
        win_rate = (
            self._wins / (self._wins + self._losses)
            if (self._wins + self._losses) > 0
            else 0.0
        )
        return AccountState(
            equity=self._equity,
            free_margin=self.free_margin,
            used_margin=self.used_margin,
            open_trades=len(self._open_trades),
            daily_pnl=self._daily_pnl,
            daily_pnl_pct=self._daily_pnl / self._daily_start_equity * 100,
            total_pnl=total_pnl,
            consecutive_losses=self._consecutive_losses,
            win_rate=win_rate,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_win(trade: Trade) -> bool:
        """A trade is a win if the remaining qty closed in profit OR if at least
        one partial TP was already banked (break-even close after TP1 is a win)."""
        return trade.pnl > 0 or trade.tp1_hit

    # ------------------------------------------------------------------
    # Gate checks
    # ------------------------------------------------------------------

    def _reset_daily_stats_if_new_day(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self._daily_date:
            self._daily_start_equity = self._equity
            self._daily_pnl = 0.0
            self._daily_losses = 0
            self._daily_date = today
            self._halted = False
            logger.info("New trading day – daily stats reset")

    def _check_halted(self) -> bool:
        if self._halted:
            logger.warning("Bot HALTED – daily drawdown or consecutive-loss limit reached")
            return True
        return False

    def _passes_risk_gates(self, signal: Signal) -> bool:
        """Return True if we can act on this signal."""
        self._reset_daily_stats_if_new_day()

        if self._check_halted():
            return False

        if self._consecutive_losses >= RISK.max_consecutive_losses:
            logger.warning(
                "SKIPPING %s – %d consecutive losses (limit=%d)",
                signal.symbol, self._consecutive_losses, RISK.max_consecutive_losses,
            )
            self._halted = True
            return False

        daily_dd = (self._daily_pnl / self._daily_start_equity) * 100
        if daily_dd <= -RISK.max_daily_drawdown_pct:
            logger.warning(
                "SKIPPING %s – daily drawdown %.2f%% exceeds limit %.2f%%",
                signal.symbol, daily_dd, RISK.max_daily_drawdown_pct,
            )
            self._halted = True
            return False

        effective_max_positions = max(0, RISK.max_open_positions - self._daily_losses)
        if len(self._open_trades) >= effective_max_positions:
            logger.info(
                "SKIPPING %s – max open positions reached (%d open, limit=%d after %d daily loss(es))",
                signal.symbol, len(self._open_trades), effective_max_positions, self._daily_losses,
            )
            return False

        for trade_id, trade in self._open_trades.items():
            if trade.signal.symbol == signal.symbol:
                if trade.signal.side != signal.side:
                    logger.warning(
                        "SKIPPING %s %s – contradictory %s position already open (trade_id=%s)",
                        signal.side.value, signal.symbol,
                        trade.signal.side.value, trade_id,
                    )
                else:
                    logger.info(
                        "SKIPPING %s – %s position already open",
                        signal.symbol, signal.side.value,
                    )
                return False

        if signal.rr_ratio < RISK.min_rr_ratio:
            logger.info(
                "SKIPPING %s – R:R %.2f < minimum %.2f",
                signal.symbol, signal.rr_ratio, RISK.min_rr_ratio,
            )
            return False

        if signal.strength == SignalStrength.WEAK:
            logger.info("SKIPPING %s – signal too weak", signal.symbol)
            return False

        max_exposure = self._equity * (RISK.max_total_exposure_pct / 100)
        if self.used_margin >= max_exposure:
            logger.info(
                "SKIPPING %s – max exposure reached (%.2f / %.2f USDT)",
                signal.symbol, self.used_margin, max_exposure,
            )
            return False

        return True

    # ------------------------------------------------------------------
    # Position sizing (fixed fractional)
    # ------------------------------------------------------------------

    def _compute_position_size(self, signal: Signal) -> Optional[Trade]:
        risk_amount = self._equity * (RISK.max_risk_per_trade_pct / 100)
        risk_distance = signal.risk_distance

        if risk_distance <= 0:
            logger.error("Invalid risk distance for %s – skipping", signal.symbol)
            return None

        quantity = risk_amount / risk_distance
        notional = quantity * signal.entry_price

        # Cap notional to remaining exposure budget so we never exceed max_total_exposure_pct
        max_exposure = self._equity * (RISK.max_total_exposure_pct / 100)
        remaining_exposure = max_exposure - self.used_margin
        if notional > remaining_exposure:
            if remaining_exposure <= 0:
                logger.info("SKIPPING %s – no remaining exposure budget", signal.symbol)
                return None
            quantity = remaining_exposure / signal.entry_price
            notional = remaining_exposure
            risk_amount = quantity * risk_distance
            logger.info(
                "Position size capped for %s: %.2f USDT (exposure limit, actual risk=%.2f USDT = %.2f%%)",
                signal.symbol, notional, risk_amount, risk_amount / self._equity * 100,
            )

        trade = Trade(
            id=str(uuid.uuid4())[:8],
            signal=signal,
            quantity=round(quantity, 6),
            notional=round(notional, 2),
            risk_amount=round(risk_amount, 2),
        )
        return trade

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def evaluate_signal(self, signal: Signal) -> Optional[Trade]:
        """Gate + size a signal. Returns a Trade or None."""
        if not self._passes_risk_gates(signal):
            return None

        trade = self._compute_position_size(signal)
        if trade is None:
            return None

        logger.info(
            "[SIGNAL ACCEPTED] %s %s | strategy=%s | strength=%s | "
            "entry=%.4f | SL=%.4f | TP=%.4f | RR=%.2f | qty=%.4f | notional=%.2f USDT",
            signal.side.value, signal.symbol, signal.strategy,
            signal.strength.value, signal.entry_price,
            signal.stop_loss, signal.take_profit,
            signal.rr_ratio, trade.quantity, trade.notional,
        )
        logger.info(
            "[SIGNAL DETAILS] %s | %s",
            signal.symbol, signal.notes,
        )
        return trade

    def open_trade(self, trade: Trade, fill_price: float) -> None:
        trade.open_price         = fill_price
        trade.opened_at          = datetime.now(timezone.utc)
        trade.status             = TradeStatus.OPEN
        trade.remaining_quantity = trade.quantity
        trade.remaining_notional = trade.notional

        signal      = trade.signal
        reward_dist = signal.reward_distance

        if signal.side == Side.LONG:
            trade.tp1_price = fill_price + (reward_dist * RISK.tp1_reward_pct / 100.0)
            trade.tp2_price = fill_price + (reward_dist * RISK.tp2_reward_pct / 100.0)
            trade.tp3_price = signal.take_profit
        else:
            trade.tp1_price = fill_price - (reward_dist * RISK.tp1_reward_pct / 100.0)
            trade.tp2_price = fill_price - (reward_dist * RISK.tp2_reward_pct / 100.0)
            trade.tp3_price = signal.take_profit
        
        self._open_trades[trade.id] = trade
        self._store.upsert(trade)
        logger.info(
            "[TRADE OPENED] id=%s | %s %s | fill=%.4f | SL=%.4f (RR=%.2f) | "
            "TP1=%.4f (50%%) | TP2=%.4f (25%%) | TP3=%.4f (25%%) | notional=%.2f USDT",
            trade.id, trade.signal.side.value, trade.signal.symbol,
            fill_price, trade.signal.stop_loss, signal.rr_ratio,
            trade.tp1_price, trade.tp2_price, trade.tp3_price,
            trade.notional,
        )

    def update_trade(self, trade_id: str, current_price: float) -> List[str]:
        """
        Update unrealised PnL and check SL/TP with partial exits.

        Returns a list of exit reasons hit this cycle (e.g. ``["tp1", "tp2"]``
        when price jumps past multiple levels at once).  Empty list means no
        exit triggered.
        """
        trade = self._open_trades.get(trade_id)
        if trade is None or not trade.is_open:
            return []

        trade.update_pnl(current_price)
        signal  = trade.signal
        is_long = signal.side == Side.LONG
        hits: List[str] = []

        # --- TP1 ----------------------------------------------------------
        if not trade.tp1_hit:
            if (is_long and current_price >= trade.tp1_price) or (not is_long and current_price <= trade.tp1_price):
                self._execute_partial_tp(trade, current_price, 1, RISK.tp1_close_pct)
                if RISK.move_sl_to_breakeven and not trade.breakeven_moved:
                    old_sl           = signal.stop_loss
                    signal.stop_loss = trade.open_price
                    trade.breakeven_moved = True
                    logger.info(
                        "[BREAKEVEN] id=%s | %s %s | SL moved: %.4f → %.4f (entry price)",
                        trade_id, signal.side.value, signal.symbol, old_sl, signal.stop_loss,
                    )
                hits.append("tp1")

        # --- TP2 ----------------------------------------------------------
        if not trade.tp2_hit and trade.tp1_hit:
            if (is_long and current_price >= trade.tp2_price) or (not is_long and current_price <= trade.tp2_price):
                self._execute_partial_tp(trade, current_price, 2, RISK.tp2_close_pct)
                hits.append("tp2")

        # --- TP3 ----------------------------------------------------------
        if not trade.tp3_hit and trade.tp2_hit:
            if (is_long and current_price >= trade.tp3_price) or (not is_long and current_price <= trade.tp3_price):
                self._execute_partial_tp(trade, current_price, 3, 100.0)
                hits.append("tp3")

        if hits:
            return hits

        # Trailing stop — only active before first partial exit
        if not trade.tp1_hit and trade.pnl_pct >= RISK.trailing_stop_activation_pct:
            if signal.side == Side.LONG:
                new_trail = current_price - trade.signal.risk_distance
                if trade.trailing_stop is None or new_trail > trade.trailing_stop:
                    trade.trailing_stop = new_trail
            else:
                new_trail = current_price + trade.signal.risk_distance
                if trade.trailing_stop is None or new_trail < trade.trailing_stop:
                    trade.trailing_stop = new_trail
        stop = trade.trailing_stop or signal.stop_loss
        if signal.side == Side.LONG:
            if current_price <= stop:
                return ["sl"]
        else:
            if current_price >= stop:
                return ["sl"]

        return []
    
    def _execute_partial_tp(self, trade: Trade, exit_price: float, tp_level: int, close_pct: float) -> None:
        qty_to_close    = trade.remaining_quantity * (close_pct / 100.0)
        notional_closed = qty_to_close * exit_price

        if trade.signal.side == Side.LONG:
            partial_pnl = (exit_price - trade.open_price) * qty_to_close
        else:
            partial_pnl = (trade.open_price - exit_price) * qty_to_close

        self._equity    += partial_pnl
        self._daily_pnl += partial_pnl

        trade.remaining_quantity -= qty_to_close
        trade.remaining_notional -= notional_closed
        trade.realized_pnl += partial_pnl

        if tp_level == 1:
            trade.tp1_hit = True
        elif tp_level == 2:
            trade.tp2_hit = True
        elif tp_level == 3:
            trade.tp3_hit = True

        trade.update_pnl(exit_price)
        self._store.upsert(trade)

        emoji = "💰"
        logger.info(
            "[TP%d HIT] %s id=%s | %s %s | price=%.4f | closed %.1f%% | "
            "partial_pnl=%.2f USDT | remaining_qty=%.4f | equity=%.2f USDT",
            tp_level, emoji, trade.id, trade.signal.side.value, trade.signal.symbol,
            exit_price, close_pct, partial_pnl, trade.remaining_quantity, self._equity
        )

    def close_trade(self, trade_id: str, close_price: float, reason: str) -> Optional[Trade]:
        """Close the remaining position (full or partial depending on TP hits)."""
        trade = self._open_trades.pop(trade_id, None)
        if trade is None:
            return None

        trade.close_price = close_price
        trade.closed_at = datetime.now(timezone.utc)
        trade.status    = TradeStatus.CLOSED

        remaining_qty = trade.remaining_quantity if trade.remaining_quantity is not None else trade.quantity
        if trade.signal.side == Side.LONG:
            final_pnl = (close_price - trade.open_price) * remaining_qty
        else:
            final_pnl = (trade.open_price - close_price) * remaining_qty

        self._equity    += final_pnl
        self._daily_pnl += final_pnl
        trade.update_pnl(close_price)  # sets trade.pnl = realized_pnl + unrealized

        is_win = self._is_win(trade)
        if is_win:
            self._wins += 1
            self._consecutive_losses = 0
        else:
            self._losses += 1
            self._daily_losses += 1
            self._consecutive_losses += 1

        self._closed_trades.append(trade)
        self._store.upsert(trade, equity_after=self._equity)

        tp_status = ""
        if trade.tp1_hit:
            tp_status = " | TP1✓"
        if trade.tp2_hit:
            tp_status += " TP2✓"
        if trade.tp3_hit:
            tp_status += " TP3✓"

        emoji = "✅" if is_win else "❌"
        logger.info(
            "[TRADE CLOSED] %s id=%s | %s %s | reason=%s%s | "
            "pnl=%.2f USDT (%.2f%%) | equity=%.2f USDT",
            emoji, trade_id, trade.signal.side.value, trade.signal.symbol,
            reason, tp_status, trade.pnl, trade.pnl_pct, self._equity,
        )
        return trade

    def get_closed_trades(self) -> List[Trade]:
        return list(self._closed_trades)
