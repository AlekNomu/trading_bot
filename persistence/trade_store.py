"""
Persistent trade history backed by SQLite (trades.db by default).

Responsibilities:
  - upsert(trade)              — insert or update on open and partial TP hits.
  - upsert(trade, equity_after) — on close: also records equity snapshot.
  - load_open_trades()         — positions still OPEN; used by RiskManager to
                                  restore live positions after a restart.
  - load_closed_trades()       — full history in chronological order; used to
                                  rebuild win/loss counters and equity baseline.
  - load_last_equity()         — equity_after from the most recent closed trade;
                                  starting point for equity after a restart.

This module is a pure persistence layer. It has no trading logic and no
awareness of config values. It is injected into RiskManager at construction
time; nothing else should import or instantiate it directly.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional

from core.models import Side, Signal, SignalStrength, Trade, TradeStatus
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS trades (
    id                 TEXT    PRIMARY KEY,
    symbol             TEXT    NOT NULL,
    side               TEXT    NOT NULL,
    strategy           TEXT    NOT NULL,
    strength           TEXT    NOT NULL,
    entry_price        REAL    NOT NULL,
    stop_loss          REAL    NOT NULL,
    take_profit        REAL    NOT NULL,
    signal_ts          TEXT    NOT NULL,
    notes              TEXT    NOT NULL DEFAULT '',
    quantity           REAL    NOT NULL,
    notional           REAL    NOT NULL,
    risk_amount        REAL    NOT NULL,
    status             TEXT    NOT NULL,
    open_price         REAL,
    close_price        REAL,
    opened_at          TEXT,
    closed_at          TEXT,
    pnl                REAL    NOT NULL DEFAULT 0.0,
    pnl_pct            REAL    NOT NULL DEFAULT 0.0,
    tp1_price          REAL,
    tp2_price          REAL,
    tp3_price          REAL,
    tp1_hit            INTEGER NOT NULL DEFAULT 0,
    tp2_hit            INTEGER NOT NULL DEFAULT 0,
    tp3_hit            INTEGER NOT NULL DEFAULT 0,
    remaining_quantity REAL,
    remaining_notional REAL,
    breakeven_moved    INTEGER NOT NULL DEFAULT 0,
    realized_pnl       REAL    NOT NULL DEFAULT 0.0,
    trailing_stop      REAL,
    equity_after       REAL    -- set only on close
)
"""

_UPSERT = """
INSERT INTO trades (
    id, symbol, side, strategy, strength, entry_price, stop_loss, take_profit,
    signal_ts, notes, quantity, notional, risk_amount, status, open_price,
    close_price, opened_at, closed_at, pnl, pnl_pct,
    tp1_price, tp2_price, tp3_price,
    tp1_hit, tp2_hit, tp3_hit,
    remaining_quantity, remaining_notional,
    breakeven_moved, realized_pnl, trailing_stop, equity_after
) VALUES (
    :id, :symbol, :side, :strategy, :strength, :entry_price, :stop_loss, :take_profit,
    :signal_ts, :notes, :quantity, :notional, :risk_amount, :status, :open_price,
    :close_price, :opened_at, :closed_at, :pnl, :pnl_pct,
    :tp1_price, :tp2_price, :tp3_price,
    :tp1_hit, :tp2_hit, :tp3_hit,
    :remaining_quantity, :remaining_notional,
    :breakeven_moved, :realized_pnl, :trailing_stop, :equity_after
)
ON CONFLICT(id) DO UPDATE SET
    stop_loss          = excluded.stop_loss,
    status             = excluded.status,
    open_price         = excluded.open_price,
    close_price        = excluded.close_price,
    opened_at          = excluded.opened_at,
    closed_at          = excluded.closed_at,
    pnl                = excluded.pnl,
    pnl_pct            = excluded.pnl_pct,
    tp1_hit            = excluded.tp1_hit,
    tp2_hit            = excluded.tp2_hit,
    tp3_hit            = excluded.tp3_hit,
    remaining_quantity = excluded.remaining_quantity,
    remaining_notional = excluded.remaining_notional,
    breakeven_moved    = excluded.breakeven_moved,
    realized_pnl       = excluded.realized_pnl,
    trailing_stop      = excluded.trailing_stop,
    equity_after       = excluded.equity_after
"""

# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _fmt(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def _parse(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s) if s is not None else None


def _to_row(trade: Trade, equity_after: Optional[float] = None) -> dict:
    sig = trade.signal
    return {
        "id":                 trade.id,
        "symbol":             sig.symbol,
        "side":               sig.side.value,
        "strategy":           sig.strategy,
        "strength":           sig.strength.value,
        "entry_price":        sig.entry_price,
        "stop_loss":          sig.stop_loss,
        "take_profit":        sig.take_profit,
        "signal_ts":          sig.timestamp.isoformat(),
        "notes":              sig.notes,
        "quantity":           trade.quantity,
        "notional":           trade.notional,
        "risk_amount":        trade.risk_amount,
        "status":             trade.status.value,
        "open_price":         trade.open_price,
        "close_price":        trade.close_price,
        "opened_at":          _fmt(trade.opened_at),
        "closed_at":          _fmt(trade.closed_at),
        "pnl":                trade.pnl,
        "pnl_pct":            trade.pnl_pct,
        "tp1_price":          trade.tp1_price,
        "tp2_price":          trade.tp2_price,
        "tp3_price":          trade.tp3_price,
        "tp1_hit":            int(trade.tp1_hit),
        "tp2_hit":            int(trade.tp2_hit),
        "tp3_hit":            int(trade.tp3_hit),
        "remaining_quantity": trade.remaining_quantity,
        "remaining_notional": trade.remaining_notional,
        "breakeven_moved":    int(trade.breakeven_moved),
        "realized_pnl":       trade.realized_pnl,
        "trailing_stop":      trade.trailing_stop,
        "equity_after":       equity_after,
    }


def _from_row(row: sqlite3.Row) -> Trade:
    signal = Signal(
        symbol=row["symbol"],
        side=Side(row["side"]),
        strategy=row["strategy"],
        strength=SignalStrength(row["strength"]),
        entry_price=row["entry_price"],
        stop_loss=row["stop_loss"],
        take_profit=row["take_profit"],
        timestamp=datetime.fromisoformat(row["signal_ts"]),
        notes=row["notes"],
    )
    return Trade(
        id=row["id"],
        signal=signal,
        quantity=row["quantity"],
        notional=row["notional"],
        risk_amount=row["risk_amount"],
        status=TradeStatus(row["status"]),
        open_price=row["open_price"],
        close_price=row["close_price"],
        opened_at=_parse(row["opened_at"]),
        closed_at=_parse(row["closed_at"]),
        pnl=row["pnl"],
        pnl_pct=row["pnl_pct"],
        tp1_price=row["tp1_price"],
        tp2_price=row["tp2_price"],
        tp3_price=row["tp3_price"],
        tp1_hit=bool(row["tp1_hit"]),
        tp2_hit=bool(row["tp2_hit"]),
        tp3_hit=bool(row["tp3_hit"]),
        remaining_quantity=row["remaining_quantity"],
        remaining_notional=row["remaining_notional"],
        breakeven_moved=bool(row["breakeven_moved"]),
        realized_pnl=row["realized_pnl"] or 0.0,
        trailing_stop=row["trailing_stop"],
    )


class TradeStore:
    """SQLite-backed persistence layer for trade history."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info("TradeStore ready | db=%s", self._db_path.resolve())

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_DDL)

    def upsert(self, trade: Trade, equity_after: Optional[float] = None) -> None:
        """Persist current trade state. Pass equity_after only on close."""
        with self._connect() as conn:
            conn.execute(_UPSERT, _to_row(trade, equity_after))

    def load_open_trades(self) -> List[Trade]:
        """Trades still marked OPEN – used to restore positions after a restart."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status = 'OPEN'"
            ).fetchall()
        return [_from_row(r) for r in rows]

    def load_closed_trades(self) -> List[Trade]:
        """Full closed trade history ordered chronologically."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY closed_at"
            ).fetchall()
        return [_from_row(r) for r in rows]

    def load_last_equity(self) -> Optional[float]:
        """Equity snapshot from the most recently closed trade, for crash recovery."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT equity_after FROM trades "
                "WHERE equity_after IS NOT NULL "
                "ORDER BY closed_at DESC LIMIT 1"
            ).fetchone()
        return float(row["equity_after"]) if row else None
