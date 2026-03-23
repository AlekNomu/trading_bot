"""
Signal overlay candlestick chart.

Renders OHLCV candles for each symbol that triggered a signal and marks:
  - Green  ▲  below the candle  →  BUY / LONG signal
  - Red    ▼  above the candle  →  SELL / SHORT signal

Entry (dashed gold), Stop-Loss (dotted red) and Take-Profit (dotted teal)
levels are drawn as horizontal reference lines.

Usage (standalone, from project root):
    python -m visualization.signal_candles
"""
from __future__ import annotations

import os
from typing import List

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

from config import CHART_OUTPUT_DIR
from core.models import Side, Signal
from utils.logger import get_logger
from visualization.style import (
    _ACCENT, _BEAR, _BG, _BULL, _BUY_CLR, _NEUTRAL, _SEL_CLR,
    draw_candles, style_ax,
)

logger = get_logger(__name__)

os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)


def _snap_to_candle(df: pd.DataFrame, ts: pd.Timestamp) -> int:
    """Return the integer position of the candle closest to *ts*."""
    try:
        idx = df.index
        if idx.tzinfo is not None:
            idx = idx.tz_convert(None)
        ts_naive = ts.tz_localize(None) if ts.tzinfo is not None else ts
        return int(abs(idx - ts_naive).argmin())
    except Exception:
        return len(df) - 1


def plot_signal_candles(
    symbol: str,
    df: pd.DataFrame,
    signals: List[Signal],
    save: bool = True,
) -> str:
    """
    Render a candlestick chart for *symbol* annotated with buy/sell signal icons.

    Parameters
    ----------
    symbol  : e.g. "BTC/USDT"
    df      : enriched OHLCV DataFrame
    signals : all signals — only those matching *symbol* are used
    save    : write PNG to CHART_OUTPUT_DIR when True
    """
    sym_signals = [s for s in signals if s.symbol == symbol]
    if df.empty or not sym_signals:
        return ""

    df = df.iloc[-120:].copy()

    fig = plt.figure(figsize=(16, 10), facecolor=_BG)
    gs = gridspec.GridSpec(3, 1, height_ratios=[4, 1, 1], hspace=0.06)

    ax_c   = fig.add_subplot(gs[0])
    ax_vol = fig.add_subplot(gs[1], sharex=ax_c)
    ax_rsi = fig.add_subplot(gs[2], sharex=ax_c)

    for ax in [ax_c, ax_vol, ax_rsi]:
        style_ax(ax)

    draw_candles(ax_c, df)

    x_left  = mdates.date2num(df.index[0])  - 1.5 / 24
    # Extra right margin so position boxes are clearly visible
    x_right = mdates.date2num(df.index[-1]) + 12.0 / 24
    ax_c.set_xlim(x_left, x_right)

    # Include signal TP/SL in price range so position boxes are never clipped
    all_prices = [float(df["low"].min()), float(df["high"].max())]
    for sig in sym_signals:
        all_prices.extend([sig.stop_loss, sig.take_profit, sig.entry_price])
    price_lo  = min(all_prices)
    price_hi  = max(all_prices)
    price_rng = price_hi - price_lo or price_hi * 0.01
    ax_c.set_ylim(price_lo - price_rng * 0.05, price_hi + price_rng * 0.10)

    for sig in sym_signals:
        sig_ts  = pd.Timestamp(sig.timestamp)
        ci      = _snap_to_candle(df, sig_ts)
        candle  = df.iloc[ci]
        x_num   = mdates.date2num(df.index[ci])
        offset  = price_rng * 0.022

        if sig.side == Side.LONG:
            ax_c.scatter(x_num, float(candle["low"]) - offset,
                         marker="^", color=_BUY_CLR, s=160, zorder=6,
                         edgecolors="white", linewidths=0.6)
        else:
            ax_c.scatter(x_num, float(candle["high"]) + offset,
                         marker="v", color=_SEL_CLR, s=160, zorder=6,
                         edgecolors="white", linewidths=0.6)

        ax_c.axhline(sig.entry_price, color=_ACCENT, linewidth=0.9, linestyle="--", alpha=0.75, zorder=1)
        ax_c.axhline(sig.stop_loss,   color=_BEAR,   linewidth=0.8, linestyle=":",  alpha=0.70, zorder=1)
        ax_c.axhline(sig.take_profit, color=_BULL,   linewidth=0.8, linestyle=":",  alpha=0.70, zorder=1)

        # Position box (TradingView style): green zone entry→TP, red zone entry→SL
        box_x = x_num
        box_w = x_right - x_num
        if box_w > 0:
            # TP zone (green)
            tp_lo = min(sig.entry_price, sig.take_profit)
            tp_hi = max(sig.entry_price, sig.take_profit)
            ax_c.add_patch(plt.Rectangle(
                (box_x, tp_lo), box_w, tp_hi - tp_lo,
                facecolor=_BULL, alpha=0.22, edgecolor="none", zorder=1,
            ))
            # SL zone (red)
            sl_lo = min(sig.entry_price, sig.stop_loss)
            sl_hi = max(sig.entry_price, sig.stop_loss)
            ax_c.add_patch(plt.Rectangle(
                (box_x, sl_lo), box_w, sl_hi - sl_lo,
                facecolor=_BEAR, alpha=0.22, edgecolor="none", zorder=1,
            ))

    if "ema_20" in df.columns:
        ax_c.plot(df.index, df["ema_20"], color="#ff9800", linewidth=0.8, alpha=0.75, label="EMA20")
    if "ema_50" in df.columns:
        ax_c.plot(df.index, df["ema_50"], color="#ce93d8", linewidth=0.8, alpha=0.75, label="EMA50")
    if "ema_200" in df.columns:
        ax_c.plot(df.index, df["ema_200"], color="#e0e0e0", linewidth=1.0, alpha=0.70, label="EMA200")
    if "bb_upper" in df.columns and "bb_lower" in df.columns:
        ax_c.fill_between(df.index, df["bb_upper"], df["bb_lower"], alpha=0.06, color=_NEUTRAL)
        ax_c.plot(df.index, df["bb_upper"], color=_NEUTRAL, linewidth=0.5, linestyle="--", alpha=0.6)
        ax_c.plot(df.index, df["bb_lower"], color=_NEUTRAL, linewidth=0.5, linestyle="--", alpha=0.6)

    strategy_names = ", ".join(sorted({s.strategy for s in sym_signals}))
    n_buy  = sum(1 for s in sym_signals if s.side == Side.LONG)
    n_sell = sum(1 for s in sym_signals if s.side == Side.SHORT)
    legend_handles = [
        mpatches.Patch(color=_BUY_CLR,  label=f"BUY / LONG  ({n_buy})"),
        mpatches.Patch(color=_SEL_CLR,  label=f"SELL / SHORT ({n_sell})"),
        mpatches.Patch(color=_ACCENT,   label="Entry price"),
        mpatches.Patch(color=_BULL,     label="Take-Profit"),
        mpatches.Patch(color=_BEAR,     label="Stop-Loss"),
        mpatches.Patch(color="#ff9800", label="EMA20"),
        mpatches.Patch(color="#ce93d8", label="EMA50"),
        mpatches.Patch(color="#e0e0e0", label="EMA200"),
    ]
    ax_c.set_title(f"{symbol}  –  Signal Review  |  {strategy_names}",
                   color="white", fontsize=11, pad=8)
    ax_c.legend(handles=legend_handles, loc="upper left", fontsize=7,
                facecolor=_BG, labelcolor="white", framealpha=0.85,
                ncol=2, columnspacing=1.0)
    ax_c.set_ylabel("Price", color="#cccccc", fontsize=8)
    plt.setp(ax_c.get_xticklabels(), visible=False)

    vol_colors = [_BULL if c >= o else _BEAR for c, o in zip(df["close"], df["open"])]
    ax_vol.bar(df.index, df["volume"],
               color=vol_colors, alpha=0.55, width=pd.Timedelta(hours=1) * 0.8)
    if "volume_sma" in df.columns:
        ax_vol.plot(df.index, df["volume_sma"], color=_ACCENT, linewidth=0.8, alpha=0.85)
    ax_vol.set_ylabel("Volume", color="#cccccc", fontsize=8)
    plt.setp(ax_vol.get_xticklabels(), visible=False)

    if "rsi" in df.columns:
        ax_rsi.plot(df.index, df["rsi"], color="#ba68c8", linewidth=1.0, label="RSI")
        ax_rsi.axhline(70, color=_BEAR, linewidth=0.6, linestyle="--", alpha=0.7)
        ax_rsi.axhline(30, color=_BULL, linewidth=0.6, linestyle="--", alpha=0.7)
        ax_rsi.fill_between(df.index, df["rsi"], 70,
                            where=df["rsi"] >= 70, alpha=0.15, color=_BEAR)
        ax_rsi.fill_between(df.index, df["rsi"], 30,
                            where=df["rsi"] <= 30, alpha=0.15, color=_BULL)
        ax_rsi.set_ylim(0, 100)
        ax_rsi.set_ylabel("RSI", color="#cccccc", fontsize=8)

        for sig in sym_signals:
            ci    = _snap_to_candle(df, pd.Timestamp(sig.timestamp))
            x_num = mdates.date2num(df.index[ci])
            rsi_v = float(df["rsi"].iloc[ci])
            color = _BUY_CLR if sig.side == Side.LONG else _SEL_CLR
            ax_rsi.scatter(x_num, rsi_v, color=color, s=50, zorder=5,
                           edgecolors="white", linewidths=0.4)

    ax_rsi.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    plt.setp(ax_rsi.get_xticklabels(), rotation=30, ha="right", fontsize=7)

    filename = f"{symbol.replace('/', '_')}_signals.png"
    path = os.path.join(CHART_OUTPUT_DIR, filename)
    if save:
        os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info("Signal chart saved → %s", path)
    plt.close(fig)
    return path if save else ""
