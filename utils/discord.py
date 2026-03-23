"""
Discord notifier – V2 feature.

Set DISCORD_WEBHOOK_URL in your .env to activate.
When the URL is empty the notifier is a silent no-op so the
rest of the bot works identically in V1.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional

from config import DISCORD_WEBHOOK_URL, RISK
from core.models import Trade, Side
from core.scoring import ScoreResult
from utils.logger import get_logger

logger = get_logger(__name__)

_ENABLED = bool(DISCORD_WEBHOOK_URL)


def _post(payload: dict, file_path: str = "") -> None:
    """Send payload to the Discord webhook, optionally with a file attachment."""
    if not _ENABLED:
        return
    try:
        import requests  # type: ignore
        if file_path and os.path.isfile(file_path):
            with open(file_path, "rb") as f:
                files = {"file": (os.path.basename(file_path), f, "image/png")}
                data = {"payload_json": json.dumps(payload)}
                resp = requests.post(DISCORD_WEBHOOK_URL, data=data, files=files, timeout=10)
        else:
            resp = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=5)
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("Discord notification failed: %s", exc)


def _embed(
    title: str,
    description: str,
    color: int,
    fields: Optional[list] = None,
    image_filename: str = "",
) -> dict:
    embed: dict = {
        "title": title,
        "description": description,
        "color": color,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "footer": {"text": "Alek Bot 🤖"},
    }
    if fields:
        embed["fields"] = fields
    if image_filename:
        embed["image"] = {"url": f"attachment://{image_filename}"}
    return {"embeds": [embed]}


def _calc_potential_gain(trade: Trade) -> float:
    """Total USDT gain if all three TPs are hit."""
    entry = trade.open_price
    qty = trade.quantity
    if entry is None or qty is None:
        return 0.0
    if trade.signal.side == Side.LONG:
        return sum([
            (trade.tp1_price - entry) * qty * RISK.tp1_close_pct / 100,
            (trade.tp2_price - entry) * qty * RISK.tp2_close_pct / 100,
            (trade.tp3_price - entry) * qty * RISK.tp3_close_pct / 100,
        ])
    return sum([
        (entry - trade.tp1_price) * qty * RISK.tp1_close_pct / 100,
        (entry - trade.tp2_price) * qty * RISK.tp2_close_pct / 100,
        (entry - trade.tp3_price) * qty * RISK.tp3_close_pct / 100,
    ])


def notify_signal(trade: Trade, score_result: ScoreResult, chart_path: str) -> None:
    if not _ENABLED:
        return
    signal = trade.signal
    is_long = signal.side == Side.LONG
    color = 0x26A69A if is_long else 0xEF5350
    emoji = "🟢" if is_long else "🔴"

    strategies_str = ", ".join(score_result.contributing_strategies)
    potential_gain = _calc_potential_gain(trade)
    effective_rr = potential_gain / trade.risk_amount if trade.risk_amount else 0.0

    image_filename = os.path.basename(chart_path) if chart_path else ""
    payload = _embed(
        title=f"{emoji} {signal.side.value} – {signal.symbol}",
        description=(
            f"**Score:** `{score_result.total_score}` "
            f"({score_result.strategy_count} strategies)\n"
            f"**Strategies:** `{strategies_str}`"
        ),
        color=color,
        fields=[
            {"name": "Entry", "value": f"`{signal.entry_price:.4f}`", "inline": True},
            {"name": "Stop Loss", "value": f"`{signal.stop_loss:.4f}`", "inline": True},
            {"name": "TP1 (50%)", "value": f"`{trade.tp1_price:.4f}`", "inline": True},
            {"name": "TP2 (75%)", "value": f"`{trade.tp2_price:.4f}`", "inline": True},
            {"name": "TP3 (100%)", "value": f"`{trade.tp3_price:.4f}`", "inline": True},
            {"name": "Risk", "value": f"`-{trade.risk_amount:.2f} USDT`", "inline": True},
            {"name": "Potential Gain", "value": f"`+{potential_gain:.2f} USDT`", "inline": True},
            {"name": "R:R", "value": f"`{effective_rr:.2f}`", "inline": True},
        ],
        image_filename=image_filename,
    )
    _post(payload, chart_path)


def notify_tp_hit(trade: Trade, level: int) -> None:
    if not _ENABLED:
        return
    payload = _embed(
        title=f"TP{level} Hit – {trade.signal.symbol}",
        description=f"**{trade.signal.side.value}** | TP{level} atteint",
        color=0xFFA726,
    )
    _post(payload)


def notify_trade_closed(trade: Trade, chart_path: str) -> None:
    if not _ENABLED:
        return
    is_loss = trade.pnl <= 0
    color = 0xEF5350 if is_loss else 0x26A69A
    emoji = "❌" if is_loss else "✅"

    if is_loss:
        image_filename = os.path.basename(chart_path) if chart_path else ""
        payload = _embed(
            title=f"{emoji} SL Hit – {trade.signal.symbol}",
            description=f"**{trade.signal.side.value}** | Stop Loss atteint",
            color=color,
            fields=[
                {"name": "Entry", "value": f"`{trade.open_price:.4f}`", "inline": True},
                {"name": "Close Price", "value": f"`{trade.close_price:.4f}`", "inline": True},
                {"name": "Loss", "value": f"`{trade.pnl:.2f} USDT`", "inline": True},
            ],
            image_filename=image_filename,
        )
        _post(payload, chart_path)
    else:
        payload = _embed(
            title=f"{emoji} Trade Closed – {trade.signal.symbol}",
            description=f"**{trade.signal.side.value}** | Position closed",
            color=color,
            fields=[
                {"name": "PnL", "value": f"`{trade.pnl:+.2f} USDT`", "inline": True},
                {"name": "PnL %", "value": f"`{trade.pnl_pct:+.2f}%`", "inline": True},
            ],
        )
        _post(payload)
