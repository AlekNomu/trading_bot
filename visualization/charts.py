"""Visualisation module – analysis, performance, and signal heatmap charts."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import CHART_OUTPUT_DIR, CHART_STYLE
from core.models import Side, Trade
from utils.logger import get_logger
from visualization.style import (
    _ACCENT, _BEAR, _BG, _BULL, _NEUTRAL, _PANEL,
    draw_candles, style_ax,
)

logger = get_logger(__name__)

sns.set_theme(style=CHART_STYLE)
os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(CHART_OUTPUT_DIR, filename)
    os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 1. Full analysis chart (price + indicators)
# ---------------------------------------------------------------------------

def plot_analysis(
    symbol: str,
    df: pd.DataFrame,
    trades: Optional[List[Trade]] = None,
    save: bool = True,
) -> str:
    fig = plt.figure(figsize=(16, 12), facecolor=_BG)
    gs = gridspec.GridSpec(4, 1, height_ratios=[3, 1, 1, 1], hspace=0.08)

    ax_price = fig.add_subplot(gs[0])
    ax_vol   = fig.add_subplot(gs[1], sharex=ax_price)
    ax_rsi   = fig.add_subplot(gs[2], sharex=ax_price)
    ax_macd  = fig.add_subplot(gs[3], sharex=ax_price)

    for ax in [ax_price, ax_vol, ax_rsi, ax_macd]:
        style_ax(ax)

    idx = df.index

    # ---- Price panel ----
    draw_candles(ax_price, df)
    ax_price.set_xlim(
        mdates.date2num(idx[0]) - 2 / 24,
        mdates.date2num(idx[-1]) + 2 / 24,
    )
    ax_price.xaxis_date()
    ax_price.plot(idx, df["ema_20"], color="#ff9800", linewidth=0.8, alpha=0.8, label="EMA20")
    ax_price.plot(idx, df["ema_50"], color="#ce93d8", linewidth=0.8, alpha=0.8, label="EMA50")
    if "ema_200" in df.columns:
        ax_price.plot(idx, df["ema_200"], color="#e0e0e0", linewidth=1.0, alpha=0.70, label="EMA200")
    ax_price.fill_between(idx, df["bb_upper"], df["bb_lower"], alpha=0.07, color=_NEUTRAL, label="BB")
    ax_price.plot(idx, df["bb_upper"], color=_NEUTRAL, linewidth=0.5, linestyle="--")
    ax_price.plot(idx, df["bb_lower"], color=_NEUTRAL, linewidth=0.5, linestyle="--")

    price_min  = float(df["low"].min())
    price_max  = float(df["high"].max())
    price_range = price_max - price_min
    ax_price.set_ylim(price_min - price_range * 0.04, price_max + price_range * 0.12)

    if trades:
        for trade in trades:
            if trade.opened_at:
                ax_price.axhline(trade.signal.entry_price, color=_ACCENT, linewidth=0.6, linestyle=":")
                ax_price.axhline(trade.signal.stop_loss,   color=_BEAR,   linewidth=0.6, linestyle=":")
                ax_price.axhline(trade.signal.take_profit, color=_BULL,   linewidth=0.6, linestyle=":")
                color  = _BULL if trade.signal.side == Side.LONG else _BEAR
                marker = "^" if trade.signal.side == Side.LONG else "v"
                ax_price.scatter([trade.opened_at], [trade.signal.entry_price],
                                 marker=marker, color=color, s=80, zorder=5)

    ax_price.set_title(f"{symbol} – Technical Analysis", color="white", fontsize=12, pad=8)
    ax_price.legend(loc="upper left", fontsize=7, facecolor=_BG, labelcolor="white")
    ax_price.set_ylabel("Price", color="#cccccc", fontsize=8)

    # ---- Volume panel ----
    colors_vol = [_BULL if c >= o else _BEAR for c, o in zip(df["close"], df["open"])]
    ax_vol.bar(idx, df["volume"], color=colors_vol, alpha=0.35, width=pd.Timedelta(hours=1) * 0.8)
    ax_vol.plot(idx, df["volume_sma"], color=_ACCENT, linewidth=4.0, alpha=0.18, zorder=3)
    ax_vol.plot(idx, df["volume_sma"], color=_ACCENT, linewidth=1.4, alpha=1.0, zorder=4, label="Vol MA")
    ax_vol.set_ylabel("Volume", color="#cccccc", fontsize=8)
    ax_vol.legend(loc="upper left", fontsize=7, facecolor=_BG, labelcolor="white")

    # ---- RSI panel ----
    ax_rsi.plot(idx, df["rsi"], color="#ba68c8", linewidth=1.0, label="RSI")
    ax_rsi.axhline(70, color=_BEAR, linewidth=0.6, linestyle="--", alpha=0.7)
    ax_rsi.axhline(30, color=_BULL, linewidth=0.6, linestyle="--", alpha=0.7)
    ax_rsi.fill_between(idx, df["rsi"], 70, where=df["rsi"] >= 70, alpha=0.15, color=_BEAR)
    ax_rsi.fill_between(idx, df["rsi"], 30, where=df["rsi"] <= 30, alpha=0.15, color=_BULL)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI", color="#cccccc", fontsize=8)
    ax_rsi.legend(loc="upper left", fontsize=7, facecolor=_BG, labelcolor="white")

    # ---- MACD panel ----
    ax_macd.plot(idx, df["macd"],        color=_BULL, linewidth=0.9, label="MACD")
    ax_macd.plot(idx, df["macd_signal"], color=_BEAR, linewidth=0.9, label="Signal")
    hist_colors = [_BULL if v >= 0 else _BEAR for v in df["macd_hist"]]
    ax_macd.bar(idx, df["macd_hist"], color=hist_colors, alpha=0.6, width=pd.Timedelta(hours=1) * 0.8)
    ax_macd.axhline(0, color=_NEUTRAL, linewidth=0.5)
    ax_macd.set_ylabel("MACD", color="#cccccc", fontsize=8)
    ax_macd.legend(loc="upper left", fontsize=7, facecolor=_BG, labelcolor="white")

    plt.setp(ax_price.get_xticklabels(), visible=False)
    plt.setp(ax_vol.get_xticklabels(),   visible=False)
    plt.setp(ax_rsi.get_xticklabels(),   visible=False)

    filename = f"{symbol.replace('/', '_')}_analysis.png"
    return _save(fig, filename) if save else ""


# ---------------------------------------------------------------------------
# 2. Portfolio performance dashboard
# ---------------------------------------------------------------------------

def plot_performance(
    trades: List[Trade],
    initial_capital: float,
    save: bool = True,
) -> str:
    if not trades:
        logger.warning("No closed trades to plot")
        return ""

    closed = [t for t in trades if t.status.value == "CLOSED"]
    if not closed:
        return ""

    pnls       = [t.pnl for t in closed]
    cumulative = initial_capital + pd.Series(pnls).cumsum()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=_BG)
    fig.suptitle("Portfolio Performance Dashboard", color="white", fontsize=14, y=1.01)

    for ax in axes.flat:
        ax.set_facecolor(_PANEL)
        ax.tick_params(colors="#cccccc", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333355")

    # --- Equity curve ---
    ax = axes[0, 0]
    ax.plot(range(len(cumulative)), cumulative.values, color=_BULL, linewidth=1.5)
    ax.fill_between(range(len(cumulative)), initial_capital, cumulative.values,
                    where=cumulative.values >= initial_capital, alpha=0.15, color=_BULL)
    ax.fill_between(range(len(cumulative)), initial_capital, cumulative.values,
                    where=cumulative.values < initial_capital, alpha=0.15, color=_BEAR)
    ax.axhline(initial_capital, color=_NEUTRAL, linewidth=0.8, linestyle="--")
    ax.set_title("Equity Curve", color="white", fontsize=10)
    ax.set_ylabel("USDT", color="#cccccc", fontsize=8)
    ax.set_xlabel("Trade #", color="#cccccc", fontsize=8)

    # --- PnL distribution ---
    ax = axes[0, 1]
    sns.histplot(pnls, bins=20, kde=True, ax=ax,
                 color=_BULL, alpha=0.6, line_kws={"linewidth": 1.5})
    ax.axvline(0, color=_BEAR, linewidth=1.0, linestyle="--")
    ax.set_title("PnL Distribution", color="white", fontsize=10)
    ax.set_xlabel("PnL (USDT)", color="#cccccc", fontsize=8)

    # --- Win rate per strategy ---
    ax = axes[1, 0]
    strategy_wins: Dict[str, List[float]] = {}
    for t in closed:
        strategy_wins.setdefault(t.signal.strategy, []).append(1 if t.pnl > 0 else 0)
    strat_names = list(strategy_wins.keys())
    win_rates   = [np.mean(v) * 100 for v in strategy_wins.values()]
    bar_colors  = [_BULL if w >= 50 else _BEAR for w in win_rates]
    ax.barh(strat_names, win_rates, color=bar_colors, alpha=0.8)
    ax.axvline(50, color=_NEUTRAL, linewidth=0.8, linestyle="--")
    ax.set_title("Win Rate by Strategy", color="white", fontsize=10)
    ax.set_xlabel("Win Rate %", color="#cccccc", fontsize=8)
    ax.set_xlim(0, 100)

    # --- Side breakdown ---
    ax = axes[1, 1]
    side_pnl: Dict[str, float] = {}
    for t in closed:
        side_pnl.setdefault(t.signal.side.value, 0.0)
        side_pnl[t.signal.side.value] += t.pnl
    ax.bar(list(side_pnl.keys()), list(side_pnl.values()),
           color=[_BULL, _BEAR], alpha=0.8)
    ax.axhline(0, color=_NEUTRAL, linewidth=0.8)
    ax.set_title("PnL by Side (LONG vs SHORT)", color="white", fontsize=10)
    ax.set_ylabel("Total PnL (USDT)", color="#cccccc", fontsize=8)

    plt.tight_layout()
    return _save(fig, "performance_dashboard.png") if save else ""


# ---------------------------------------------------------------------------
# 3. Signal heatmap across symbols
# ---------------------------------------------------------------------------

def plot_signal_heatmap(
    signal_matrix: pd.DataFrame,
    save: bool = True,
) -> str:
    """signal_matrix: rows=symbols, cols=strategies, values=signal strength (0/1/2)."""
    if signal_matrix.empty:
        return ""

    fig, ax = plt.subplots(figsize=(12, 8), facecolor=_BG)
    ax.set_facecolor(_PANEL)

    cmap = sns.color_palette([_PANEL, _BULL, _ACCENT], as_cmap=True)
    sns.heatmap(
        signal_matrix, annot=True, fmt=".0f",
        cmap=cmap, ax=ax,
        linewidths=0.5, linecolor=_BG,
        cbar_kws={"label": "Signal Strength"},
        annot_kws={"size": 8, "color": "white"},
        square=False, xticklabels=True, yticklabels=True,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_title("Signal Heatmap – All Symbols & Strategies", color="white", fontsize=12, pad=15)
    ax.tick_params(colors="#cccccc", labelsize=9)
    plt.tight_layout()

    return _save(fig, "signal_heatmap.png") if save else ""
