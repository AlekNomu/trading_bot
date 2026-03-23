"""
Historical signal replay chart.

Slides a window over every candle in the dataset (from the minimum
indicator warm-up candle to the end), runs all strategies at each
position, and marks every signal that would have fired:

  - Green triangle below candle  →  BUY / LONG
  - Red   triangle above candle  →  SELL / SHORT

Output: charts/<SYMBOL>_backtest.png

Called exclusively from ``engine.run_backtest`` (the ``--backtest`` CLI flag).
"""
from __future__ import annotations

import logging
import os
from typing import List, Tuple

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd

from dataclasses import dataclass

from config import CHART_OUTPUT_DIR, RISK
from core.models import Side, Signal
from core.scoring import ScoreAggregator
from strategies.base import BaseStrategy
from utils.logger import get_logger
from visualization.style import (
    _ACCENT, _BEAR, _BG, _BULL, _BUY_CLR, _NEUTRAL, _SEL_CLR,
    draw_candles, style_ax,
)

logger = get_logger(__name__)

os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)

# Minimum window size before starting the replay.  Each strategy has its
# own MIN_CANDLES guard, so we only need enough for the lightest strategy.
MIN_LOOKBACK = 30

_scorer = ScoreAggregator()


def _replay_signals(
    symbol: str,
    df: pd.DataFrame,
    strategies: List[BaseStrategy],
    min_lookback: int,
) -> List[Signal]:
    """
    Walk forward through every candle from *min_lookback* to the end.

    At each position *i*:
      1. Feed ``df.iloc[:i+1]`` to every strategy.
      2. Pass raw signals to ScoreAggregator with the candle's own timestamp
         so weekend detection reflects the historical date, not wall time.
      3. Stamp the accepted signal with the actual candle timestamp.
      4. Enforce the cooldown from RISK.signal_cooldown_hours.

    Strategy loggers are silenced during the replay to keep the log clean.
    """
    signals: List[Signal] = []
    last_signal_ts: pd.Timestamp | None = None
    cooldown = pd.Timedelta(hours=RISK.signal_cooldown_hours)

    logging.disable(logging.WARNING)
    try:
        for i in range(min_lookback, len(df)):
            window    = df.iloc[: i + 1]
            candle_ts = df.index[i]

            if last_signal_ts is not None and (candle_ts - last_signal_ts) < cooldown:
                continue

            candle_sigs: List[Signal] = []
            for strategy in strategies:
                try:
                    candle_sigs.extend(strategy.generate_signals(symbol, window))
                except Exception:
                    pass

            results = _scorer.aggregate(candle_sigs, as_of=candle_ts.to_pydatetime())
            if results:
                accepted = results[0].best_signal
                accepted.timestamp = candle_ts.to_pydatetime()
                signals.append(accepted)
                last_signal_ts = candle_ts

    finally:
        logging.disable(logging.NOTSET)

    return signals


@dataclass
class BacktestStats:
    """Aggregated win/loss statistics from a backtest replay."""
    wins: int = 0
    losses: int = 0
    breakevens: int = 0
    open: int = 0  # signal never resolved within available data

    @property
    def total_closed(self) -> int:
        return self.wins + self.losses + self.breakevens

    @property
    def win_rate(self) -> float:
        if self.total_closed == 0:
            return 0.0
        return self.wins / self.total_closed * 100


def _simulate_outcomes(
    signals: List[Signal],
    df: pd.DataFrame,
) -> BacktestStats:
    """
    Walk forward after each signal to determine if TP1 or SL was hit first.

    Win  = TP1 reached (even if SL hit later at breakeven).
    Loss = SL reached before TP1.
    """
    stats = BacktestStats()

    for sig in signals:
        entry = sig.entry_price
        sl = sig.stop_loss
        reward_dist = sig.reward_distance

        if sig.side == Side.LONG:
            tp1 = entry + reward_dist * RISK.tp1_reward_pct / 100.0
        else:
            tp1 = entry - reward_dist * RISK.tp1_reward_pct / 100.0

        sig_ts = pd.Timestamp(sig.timestamp)
        future = df.loc[df.index > sig_ts]
        if future.empty:
            stats.open += 1
            continue

        resolved = False
        tp1_hit = False
        for _, candle in future.iterrows():
            high = float(candle["high"])
            low = float(candle["low"])

            if sig.side == Side.LONG:
                if not tp1_hit and low <= sl:
                    stats.losses += 1
                    resolved = True
                    break
                if high >= tp1:
                    tp1_hit = True
                    # SL moves to breakeven after TP1
                    sl = entry
            else:
                if not tp1_hit and high >= sl:
                    stats.losses += 1
                    resolved = True
                    break
                if low <= tp1:
                    tp1_hit = True
                    sl = entry

        if not resolved:
            if tp1_hit:
                stats.wins += 1
            else:
                stats.open += 1

    return stats


def _build_marker_data(
    signals: List[Signal],
    df: pd.DataFrame,
    offset: float,
) -> Tuple[List, List, List, List, List, List]:
    """
    Return six lists: buy_xs, buy_ys, sell_xs, sell_ys, buy_rsi, sell_rsi.

    Timestamps come from ``_replay_signals`` which assigns them directly
    from ``df.index``, so they are always exact matches.
    """
    buy_xs, buy_ys, buy_rsi   = [], [], []
    sell_xs, sell_ys, sell_rsi = [], [], []

    has_rsi = "rsi" in df.columns

    for sig in signals:
        ts = pd.Timestamp(sig.timestamp)
        candle = df.loc[ts]
        rsi_v = float(candle["rsi"]) if has_rsi else 50.0

        if sig.side == Side.LONG:
            buy_xs.append(ts)
            buy_ys.append(float(candle["low"]) - offset)
            buy_rsi.append(rsi_v)
        else:
            sell_xs.append(ts)
            sell_ys.append(float(candle["high"]) + offset)
            sell_rsi.append(rsi_v)

    return buy_xs, buy_ys, sell_xs, sell_ys, buy_rsi, sell_rsi


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_backtest_signals(
    symbol: str,
    df: pd.DataFrame,
    strategies: List[BaseStrategy],
) -> Tuple[str, List[Signal], BacktestStats]:
    """
    Render a full-history candlestick chart annotated with every buy/sell
    signal that the strategies would have generated across all candles.

    Returns
    -------
    (path, signals) — path of saved PNG and the list of signals produced
    by the replay.
    """
    if df.empty or not strategies:
        return "", [], BacktestStats()

    min_lookback = min(MIN_LOOKBACK, len(df) - 2)

    signals = _replay_signals(symbol, df, strategies, min_lookback)
    n_buy  = sum(1 for s in signals if s.side == Side.LONG)
    n_sell = sum(1 for s in signals if s.side == Side.SHORT)
    logger.info(
        "Replay: %s | %d total signals (%d long, %d short)",
        symbol, len(signals), n_buy, n_sell,
    )

    # ── Price range & offset for markers ────────────────────────────────
    price_lo  = float(df["low"].min())
    price_hi  = float(df["high"].max())
    price_rng = price_hi - price_lo or price_hi * 0.01
    offset    = price_rng * 0.017

    buy_xs, buy_ys, sell_xs, sell_ys, buy_rsi, sell_rsi = _build_marker_data(
        signals, df, offset
    )

    # ── Figure layout ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 11), facecolor=_BG)
    gs = gridspec.GridSpec(3, 1, height_ratios=[4, 1, 1], hspace=0.06)
    ax_c   = fig.add_subplot(gs[0])
    ax_vol = fig.add_subplot(gs[1], sharex=ax_c)
    ax_rsi = fig.add_subplot(gs[2], sharex=ax_c)

    for ax in [ax_c, ax_vol, ax_rsi]:
        style_ax(ax)

    # ── Candlesticks ─────────────────────────────────────────────────────
    draw_candles(ax_c, df)

    ax_c.set_xlim(
        mdates.date2num(df.index[0])  - 2 / 24,
        mdates.date2num(df.index[-1]) + 2 / 24,
    )
    ax_c.set_ylim(
        price_lo - price_rng * 0.04,
        price_hi + price_rng * 0.16,
    )

    # ── Signal markers ───────────────────────────────────────────────────
    if buy_xs:
        ax_c.scatter(
            buy_xs, buy_ys, marker="^", color=_BUY_CLR, s=80,
            zorder=6, edgecolors="white", linewidths=0.5, alpha=0.92,
            label=f"BUY / LONG  ({n_buy})",
        )
    if sell_xs:
        ax_c.scatter(
            sell_xs, sell_ys, marker="v", color=_SEL_CLR, s=80,
            zorder=6, edgecolors="white", linewidths=0.5, alpha=0.92,
            label=f"SELL / SHORT ({n_sell})",
        )

    # ── Indicator overlays ───────────────────────────────────────────────
    if "ema_20" in df.columns:
        ax_c.plot(df.index, df["ema_20"], color="#ff9800",
                  linewidth=0.8, alpha=0.75, label="EMA20")
    if "ema_50" in df.columns:
        ax_c.plot(df.index, df["ema_50"], color="#ce93d8",
                  linewidth=0.8, alpha=0.75, label="EMA50")
    if "ema_200" in df.columns:
        ax_c.plot(df.index, df["ema_200"], color="#e0e0e0",
                  linewidth=1.0, alpha=0.70, label="EMA200")
    if "bb_upper" in df.columns and "bb_lower" in df.columns:
        ax_c.fill_between(df.index, df["bb_upper"], df["bb_lower"],
                          alpha=0.06, color=_NEUTRAL)
        ax_c.plot(df.index, df["bb_upper"], color=_NEUTRAL,
                  linewidth=0.5, linestyle="--", alpha=0.5)
        ax_c.plot(df.index, df["bb_lower"], color=_NEUTRAL,
                  linewidth=0.5, linestyle="--", alpha=0.5)

    strategy_names = "  ·  ".join(s.name for s in strategies)
    ax_c.set_title(
        f"{symbol}  –  Backtest Signal Replay  "
        f"|  {len(df)} candles  |  {strategy_names}",
        color="white", fontsize=10, pad=8,
    )
    ax_c.legend(
        loc="upper left", fontsize=8, facecolor=_BG,
        labelcolor="white", framealpha=0.85, ncol=3,
    )
    ax_c.set_ylabel("Price", color="#cccccc", fontsize=8)
    plt.setp(ax_c.get_xticklabels(), visible=False)

    # ── Volume ───────────────────────────────────────────────────────────
    vol_colors = [_BULL if c >= o else _BEAR
                  for c, o in zip(df["close"], df["open"])]
    ax_vol.bar(df.index, df["volume"], color=vol_colors, alpha=0.55,
               width=pd.Timedelta(hours=1) * 0.8)
    if "volume_sma" in df.columns:
        ax_vol.plot(df.index, df["volume_sma"], color=_ACCENT,
                    linewidth=0.8, alpha=0.85)
    ax_vol.set_ylabel("Volume", color="#cccccc", fontsize=8)
    plt.setp(ax_vol.get_xticklabels(), visible=False)

    # ── RSI ──────────────────────────────────────────────────────────────
    if "rsi" in df.columns:
        ax_rsi.plot(df.index, df["rsi"], color="#ba68c8", linewidth=1.0)
        ax_rsi.axhline(70, color=_BEAR, linewidth=0.6, linestyle="--", alpha=0.7)
        ax_rsi.axhline(30, color=_BULL, linewidth=0.6, linestyle="--", alpha=0.7)
        ax_rsi.fill_between(df.index, df["rsi"], 70,
                            where=df["rsi"] >= 70, alpha=0.15, color=_BEAR)
        ax_rsi.fill_between(df.index, df["rsi"], 30,
                            where=df["rsi"] <= 30, alpha=0.15, color=_BULL)
        ax_rsi.set_ylim(0, 100)
        ax_rsi.set_ylabel("RSI", color="#cccccc", fontsize=8)

        if buy_xs:
            ax_rsi.scatter(buy_xs, buy_rsi, color=_BUY_CLR, s=22,
                           zorder=5, edgecolors="none", alpha=0.80)
        if sell_xs:
            ax_rsi.scatter(sell_xs, sell_rsi, color=_SEL_CLR, s=22,
                           zorder=5, edgecolors="none", alpha=0.80)

    ax_rsi.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    plt.setp(ax_rsi.get_xticklabels(), rotation=30, ha="right", fontsize=7)

    # ── Save ─────────────────────────────────────────────────────────────
    filename = f"{symbol.replace('/', '_')}_backtest.png"
    path = os.path.join(CHART_OUTPUT_DIR, filename)
    fig.savefig(path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

    stats = _simulate_outcomes(signals, df)
    return path, signals, stats
