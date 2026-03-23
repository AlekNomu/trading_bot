"""
Signal scoring and aggregation.

Replaces the old confluence-count system with a continuous conviction score
(0 → 100) that combines every strategy's assessment of a given symbol.

Score → action mapping (all thresholds live in SCORING config):
  score > strong_buy_threshold  → STRONG BUY  → SignalStrength.STRONG
  score > buy_threshold         → BUY          → SignalStrength.MODERATE
  otherwise                     → no trade     → result excluded

Enforcement rules (not duplicated elsewhere):
  1. Directional conflict on the same symbol   → symbol skipped entirely.
  2. At most one contribution per strategy     → keep the strongest signal.
  3. Raw score is capped at 100 before time adjustments.
  4. Weekend factor (penalty) or US session factor (boost) applied after cap.
     Weekend and US session are mutually exclusive.
  5. Minimum strategy count must be met        → enforced after deduplication.
  6. Only results above buy_threshold are returned.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from config import SCORING
from core.models import Signal, SignalStrength, Side
from utils.logger import get_logger

logger = get_logger(__name__)

_SCORE_MAP: Dict[SignalStrength, int] = {
    SignalStrength.STRONG:   SCORING.score_strong,
    SignalStrength.MODERATE: SCORING.score_moderate,
    SignalStrength.WEAK:     SCORING.score_weak,
}

_ET = ZoneInfo("America/New_York")
_US_OPEN  = time(9, 30)
_US_CLOSE = time(16, 0)


@dataclass
class ScoreResult:
    """Aggregated conviction score for a single symbol/side."""
    symbol: str
    side: Side
    total_score: int
    best_signal: Signal                  # strength updated to reflect total_score
    contributing_strategies: List[str] = field(default_factory=list)
    strategy_count: int = 0
    weekend_penalty_applied: bool = False
    us_session_boost_applied: bool = False


class ScoreAggregator:
    """
    Combines per-strategy signals into a single conviction score per symbol.

    The same instance is safe to reuse across cycles (it is stateless).
    Pass ``as_of`` to override the reference datetime — used by the backtest
    chart so weekend detection reflects the historical candle, not wall time.
    """

    def aggregate(
        self,
        signals: List[Signal],
        as_of: Optional[datetime] = None,
    ) -> List[ScoreResult]:
        """
        Return scored, filtered, sorted results.
        Results below buy_threshold are excluded.
        """
        now = as_of or datetime.now(timezone.utc)
        is_weekend = now.weekday() >= 5  # 5 = Saturday, 6 = Sunday

        # US equity session: 09:30–16:00 Eastern (handles DST automatically)
        now_et = now.astimezone(_ET)
        is_us_session = (
            not is_weekend and _US_OPEN <= now_et.time() < _US_CLOSE
        )

        by_symbol: Dict[str, List[Signal]] = defaultdict(list)
        for sig in signals:
            by_symbol[sig.symbol].append(sig)

        results: List[ScoreResult] = []

        for symbol, sigs in by_symbol.items():
            # ── 1. Direction conflict ──────────────────────────────────────
            sides = {sig.side for sig in sigs}
            if len(sides) > 1:
                logger.warning(
                    "SCORE CONFLICT | %s – strategies disagree on direction (%s), skipping",
                    symbol,
                    " vs ".join(f"{s.strategy}:{s.side.value}" for s in sigs[:2]),
                )
                continue

            # ── 2. Deduplicate: one entry per strategy (keep strongest) ───
            by_strategy: Dict[str, Signal] = {}
            for sig in sigs:
                existing = by_strategy.get(sig.strategy)
                if existing is None or _SCORE_MAP[sig.strength] > _SCORE_MAP[existing.strength]:
                    by_strategy[sig.strategy] = sig
            unique_sigs = list(by_strategy.values())

            # ── 3. Minimum strategy count ─────────────────────────────────
            if len(unique_sigs) < SCORING.min_strategy_count:
                continue

            # ── 4. Sum scores, cap at 100 ─────────────────────────────────
            raw_score = min(100, sum(_SCORE_MAP[s.strength] for s in unique_sigs))

            # ── 5. Time-based adjustments ───────────────────────────────────
            weekend_applied = False
            us_session_applied = False
            if is_weekend:
                raw_score = int(raw_score * SCORING.weekend_factor)
                weekend_applied = True
            elif is_us_session:
                raw_score = min(100, int(raw_score * SCORING.us_market_factor))
                us_session_applied = True

            # ── 6. Threshold gate ─────────────────────────────────────────
            if raw_score <= SCORING.buy_threshold:
                continue

            # ── 7. Select best signal, update strength ────────────────────
            best = max(unique_sigs, key=lambda s: (_SCORE_MAP[s.strength], s.rr_ratio))

            # Build breakdown BEFORE mutating best.strength so the log
            # reflects the original per-strategy contributions.
            label = "STRONG BUY" if raw_score > SCORING.strong_buy_threshold else "BUY"
            breakdown = ", ".join(
                f"{s.strategy}={_SCORE_MAP[s.strength]}" for s in unique_sigs
            )

            best.strength = (
                SignalStrength.STRONG
                if raw_score > SCORING.strong_buy_threshold
                else SignalStrength.MODERATE
            )
            time_note = (
                " [weekend penalty]" if weekend_applied
                else " [US session boost]" if us_session_applied
                else ""
            )
            logger.info(
                "SCORE | %s %s | %d pts → %s%s | strategies: %s",
                best.side.value, symbol, raw_score, label, time_note, breakdown,
            )

            results.append(ScoreResult(
                symbol=symbol,
                side=best.side,
                total_score=raw_score,
                best_signal=best,
                contributing_strategies=[s.strategy for s in unique_sigs],
                strategy_count=len(unique_sigs),
                weekend_penalty_applied=weekend_applied,
                us_session_boost_applied=us_session_applied,
            ))

        results.sort(key=lambda r: (r.total_score, r.best_signal.rr_ratio), reverse=True)
        return results
