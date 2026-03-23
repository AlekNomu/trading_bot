"""Shared palette, axis styling, and candle drawing for all chart modules."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

_BULL    = "#26a69a"
_BEAR    = "#ef5350"
_NEUTRAL = "#90a4ae"
_ACCENT  = "#ffd700"
_BG      = "#1a1a2e"
_PANEL   = "#0d0d1a"
_BUY_CLR = "#00e676"
_SEL_CLR = "#ff1744"


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors="#cccccc", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#333355")
    ax.spines["left"].set_color("#333355")


def draw_candles(ax: plt.Axes, df: pd.DataFrame) -> None:
    candle_width = 0.7 / 24  # 42 min in day-units for 1h candles
    for ts, row in df.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = _BULL if c >= o else _BEAR
        x = mdates.date2num(ts)
        body_bottom = min(o, c)
        body_height = max(abs(c - o), (h - l) * 0.001)
        ax.add_patch(mpatches.Rectangle(
            (x - candle_width / 2, body_bottom), candle_width, body_height,
            facecolor=color, edgecolor=color, alpha=0.90, linewidth=0.3, zorder=3,
        ))
        ax.plot([x, x], [l, h], color=color, linewidth=0.8, alpha=0.85, zorder=2)
