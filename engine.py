"""
Bot engine – orchestrates all components in a single scan cycle.

Cycle summary:
  1. Fetch OHLCV for all symbols.
  2. Compute indicators.
  3. BTC regime analysis.
  4-5. Strategy scan + scoring (skipped entirely when no position capacity).
       ScoreAggregator handles direction conflicts, dedup, weekend penalty
       and score thresholds — the engine just iterates the results.
  6. Update open trades: mark-to-market, partial TPs, SL/TP exits.
  7. Account summary log.
  8. Charts.

Usage:
    python -m trading_bot.engine          # run one full cycle
    python -m trading_bot.engine --loop   # run continuously (60s sleep)
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List

import pandas as pd

from config import RISK, TIMEFRAMES, TRADES_DB_PATH, WATCHLIST
from core.indicators import add_all_indicators
from core.models import Signal, Side
from core.scoring import ScoreAggregator
from data.fetcher import DataFetcher
from persistence.trade_store import TradeStore
from risk.manager import RiskManager
from strategies import create_strategies
from strategies.btc_regime import BTCRegimeAnalyzer, MarketRegime
from utils.discord import notify_signal, notify_tp_hit, notify_trade_closed
from utils.logger import get_logger
from utils.notifier import Notifier
from visualization import charts
from visualization.signal_candles import plot_signal_candles

logger = get_logger(__name__)


class TradingEngine:
    """
    Central orchestrator.

    Cycle:
      1. Fetch OHLCV for all symbols
      2. Compute indicators
      3. Run all strategies → collect signals
      4. Risk-filter signals → open trades
      5. Update open trades (check SL/TP)
      6. Produce charts and account summary
    """

    def __init__(self) -> None:
        self.fetcher = DataFetcher()
        self.risk = RiskManager(TradeStore(TRADES_DB_PATH))
        self.btc_regime = BTCRegimeAnalyzer()
        self.scorer = ScoreAggregator()
        self.strategies = create_strategies()

        # Notification dispatcher — add listeners here
        self.notifier = Notifier()
        self.notifier.on_signal(notify_signal)
        self.notifier.on_tp_hit(notify_tp_hit)
        self.notifier.on_trade_closed(notify_trade_closed)

        # Track last account state for logging only when changed
        self._last_account_log: Dict = {}
        # Cooldown tracker: symbol -> timestamp of last accepted signal
        self._last_signal_time: Dict[str, datetime] = {}
        self._signal_cooldown = timedelta(hours=RISK.signal_cooldown_hours)
        logger.info(
            "TradingEngine ready | %d strategies | %d symbols | BTC regime filter: ENABLED",
            len(self.strategies), len(WATCHLIST),
        )

    # ------------------------------------------------------------------
    # Core cycle
    # ------------------------------------------------------------------

    def run_cycle(self) -> None:
        # 1. Fetch data
        timeframe = TIMEFRAMES["intraday"]
        raw_data = self.fetcher.fetch_all_ohlcv(WATCHLIST, timeframe=timeframe)

        # 2. Enrich with indicators
        enriched: Dict[str, pd.DataFrame] = {}
        for symbol, df in raw_data.items():
            enriched[symbol] = add_all_indicators(df)

        # 2b. Analyze BTC market regime (filter for altcoin trades)
        btc_regime = MarketRegime.NEUTRAL
        if "BTC/USDT" in enriched:
            btc_regime = self.btc_regime.analyze_regime(enriched["BTC/USDT"])
        else:
            logger.warning("BTC/USDT not in watchlist – regime filter disabled")

        # 3-5. Strategy scan + signal evaluation (skipped when no capacity)
        all_signals: List[Signal] = []
        accepted_signals: List[Signal] = []
        if not self.risk.can_open_position:
            logger.info(
                "Position capacity full – skipping strategy scan (%d open)",
                len(self.risk.open_trades),
            )
        else:
            # 3. Generate signals
            for symbol, df in enriched.items():
                for strategy in self.strategies:
                    try:
                        sigs = strategy.generate_signals(symbol, df)
                        all_signals.extend(sigs)
                    except Exception as exc:
                        logger.error(
                            "Strategy %s failed on %s: %s", strategy.name, symbol, exc
                        )

            # 3b. Hard-block signals in extreme counter-trend regimes
            filtered_signals: List[Signal] = []
            for signal in all_signals:
                if signal.symbol == "BTC/USDT":
                    filtered_signals.append(signal)
                    continue
                if signal.side == Side.LONG:
                    if self.btc_regime.should_allow_long(btc_regime):
                        filtered_signals.append(signal)
                    else:
                        logger.info(
                            "FILTERED by BTC regime | %s LONG rejected | BTC regime: %s",
                            signal.symbol, btc_regime.value,
                        )
                elif signal.side == Side.SHORT:
                    if self.btc_regime.should_allow_short(btc_regime):
                        filtered_signals.append(signal)
                    else:
                        logger.info(
                            "FILTERED by BTC regime | %s SHORT rejected | BTC regime: %s",
                            signal.symbol, btc_regime.value,
                        )

            # 4. Score aggregation – direction conflict check, dedup, weekend
            #    penalty and threshold gate all happen inside ScoreAggregator.
            scored = self.scorer.aggregate(filtered_signals)

            # 4b. Counter-trend gate: in mild BEARISH/BULLISH regime,
            #     only allow signals that reached STRONG_BUY score.
            regime_filtered: List = []
            for result in scored:
                if result.best_signal.symbol == "BTC/USDT":
                    regime_filtered.append(result)
                    continue
                side = result.best_signal.side
                if side == Side.LONG:
                    allowed = self.btc_regime.should_allow_long(btc_regime, result.total_score)
                else:
                    allowed = self.btc_regime.should_allow_short(btc_regime, result.total_score)
                if allowed:
                    regime_filtered.append(result)
                else:
                    logger.info(
                        "FILTERED by BTC regime (score) | %s %s score=%d < STRONG_BUY | BTC regime: %s",
                        side.value, result.symbol, result.total_score, btc_regime.value,
                    )

            # 5. Evaluate scored signals through risk manager
            now = datetime.now(timezone.utc)
            for result in regime_filtered:
                signal = result.best_signal
                last_ts = self._last_signal_time.get(signal.symbol)
                if last_ts is not None and (now - last_ts) < self._signal_cooldown:
                    remaining = self._signal_cooldown - (now - last_ts)
                    logger.info(
                        "COOLDOWN | %s | next signal in %s",
                        signal.symbol, str(remaining).split(".")[0],
                    )
                    continue

                trade = self.risk.evaluate_signal(signal)
                if trade is not None:
                    self.risk.open_trade(trade, fill_price=signal.entry_price)

                    # Generate signal chart for notification
                    chart_path = ""
                    sym_df = enriched.get(signal.symbol)
                    if sym_df is not None:
                        try:
                            chart_path = plot_signal_candles(signal.symbol, sym_df, [signal])
                        except Exception:
                            pass

                    self.notifier.signal_accepted(trade, result, chart_path)
                    accepted_signals.append(signal)
                    self._last_signal_time[signal.symbol] = now

                    if not self.risk.can_open_position:
                        break

        # 6. Simulate price update for open trades and check exits
        self._update_open_trades(enriched)

        # 7. Summary
        self._log_account_summary()

        # 8. Visualisation
        self._produce_charts(enriched, accepted_signals)

        # 9. Purge stale cooldown entries
        self._cleanup_cooldowns()

    def _update_open_trades(self, enriched: Dict[str, pd.DataFrame]) -> None:
        """Simulate mark-to-market and SL/TP checks for open positions."""
        for trade_id, trade in list(self.risk.open_trades.items()):
            sym = trade.signal.symbol
            df = enriched.get(sym)
            if df is None:
                continue
            current_price = float(df["close"].iloc[-1])
            exit_reasons = self.risk.update_trade(trade_id, current_price)

            if exit_reasons:
                for reason in exit_reasons:
                    if reason in ["tp1", "tp2"]:
                        trade.update_pnl(current_price)
                        self.notifier.tp_hit(trade, int(reason[-1]))

                    elif reason in ["tp3", "sl"]:
                        close_price = trade.tp3_price if reason == "tp3" else trade.signal.stop_loss

                        chart_path = ""
                        if reason == "sl" and df is not None:
                            try:
                                chart_path = plot_signal_candles(sym, df, [trade.signal])
                            except Exception:
                                pass

                        closed = self.risk.close_trade(trade_id, close_price, reason.upper())
                        if closed:
                            self.notifier.trade_closed(closed, chart_path)
            else:
                # No exit - just update unrealized PnL
                trade.update_pnl(current_price)
                
                # Build TP hit indicators
                tp_indicators = ""
                if trade.tp1_hit:
                    tp_indicators += " | TP1✓"
                if trade.tp2_hit:
                    tp_indicators += " TP2✓"
                
                # Show remaining quantity if partial exits occurred
                remaining_info = ""
                if trade.remaining_quantity and trade.remaining_quantity < trade.quantity:
                    remaining_pct = (trade.remaining_quantity / trade.quantity) * 100
                    remaining_info = f" | remaining={remaining_pct:.0f}%"
                
                logger.info(
                    "[TRADE UPDATE] id=%s | %s %s | price=%.4f%s%s | "
                    "unrealised pnl=%.2f USDT (%.2f%%)",
                    trade_id, trade.signal.side.value, sym,
                    current_price, tp_indicators, remaining_info,
                    trade.pnl, trade.pnl_pct,
                )

    def _log_account_summary(self) -> None:
        acc = self.risk.get_account_state()
        
        # Create current state snapshot for comparison
        current_state = {
            "equity": round(acc.equity, 2),
            "free": round(acc.free_margin, 2),
            "used": round(acc.used_margin, 2),
            "open": acc.open_trades,
            "daily_pnl": round(acc.daily_pnl, 2),
            "total_pnl": round(acc.total_pnl, 2),
            "win_rate": round(acc.win_rate * 100, 0),
            "consec_losses": acc.consecutive_losses,
        }
        
        # Only log if state has changed
        if current_state != self._last_account_log:
            logger.info(
                "ACCOUNT | equity=%.2f USDT | free=%.2f | used=%.2f | "
                "open=%d | daily_pnl=%.2f (%.2f%%) | total_pnl=%.2f | "
                "win_rate=%.0f%% | consec_losses=%d",
                acc.equity, acc.free_margin, acc.used_margin,
                acc.open_trades, acc.daily_pnl, acc.daily_pnl_pct,
                acc.total_pnl, acc.win_rate * 100, acc.consecutive_losses,
            )
            self._last_account_log = current_state

    def _cleanup_cooldowns(self) -> None:
        """Remove cooldown entries older than the cooldown window."""
        if not self._last_signal_time:
            return
        cutoff = datetime.now(timezone.utc) - self._signal_cooldown
        expired = [sym for sym, ts in self._last_signal_time.items() if ts < cutoff]
        for sym in expired:
            del self._last_signal_time[sym]

    def _produce_charts(
        self, enriched: Dict[str, pd.DataFrame], signals: List[Signal]
    ) -> None:
        # Analysis chart for BTC (main reference)
        btc_df = enriched.get("BTC/USDT")
        if btc_df is not None:
            charts.plot_analysis("BTC/USDT", btc_df, trades=list(self.risk.open_trades.values()))

        # Performance dashboard (if we have closed trades)
        closed = self.risk.get_closed_trades()
        if closed:
            charts.plot_performance(closed, RISK.initial_capital)

        # Signal overlay candlestick charts – only for accepted signals
        symbols_with_signals = {sig.symbol for sig in signals}
        for sym in symbols_with_signals:
            sym_df = enriched.get(sym)
            if sym_df is not None:
                plot_signal_candles(sym, sym_df, signals)

# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

def main(loop: bool = False, interval_seconds: int = 60) -> None:
    engine = TradingEngine()
    if loop:
        logger.info("Running in loop mode – interval=%ds", interval_seconds)
        while True:
            try:
                engine.run_cycle()
            except KeyboardInterrupt:
                logger.info("Bot stopped by user")
                break
            except Exception as exc:
                logger.error("Cycle error: %s", exc, exc_info=True)
            time.sleep(interval_seconds)
    else:
        engine.run_cycle()


def run_backtest(symbols: List[str] | None = None) -> None:
    """Fetch data for all watchlist symbols and generate backtest charts."""
    from visualization.backtest_chart import BacktestStats, plot_backtest_signals

    targets = symbols or WATCHLIST
    fetcher = DataFetcher()
    strategies = create_strategies()
    timeframe = TIMEFRAMES["intraday"]

    total_long = 0
    total_short = 0
    total_stats = BacktestStats()

    for symbol in targets:
        raw = fetcher.fetch_all_ohlcv([symbol], timeframe=timeframe)
        df = raw.get(symbol)
        if df is None or df.empty:
            logger.warning("No data for %s – skipping", symbol)
            continue

        df = add_all_indicators(df)
        _, signals, stats = plot_backtest_signals(symbol, df, strategies)

        longs = sum(1 for s in signals if s.side == Side.LONG)
        shorts = sum(1 for s in signals if s.side == Side.SHORT)
        total_long += longs
        total_short += shorts
        total_stats.wins += stats.wins
        total_stats.losses += stats.losses
        total_stats.breakevens += stats.breakevens
        total_stats.open += stats.open

        if stats.total_closed > 0:
            print(f"  {symbol:<12s}  W={stats.wins}  L={stats.losses}  WR={stats.win_rate:.1f}%")

    print(f"\nBacktest complete — {len(targets)} symbols")
    print(f"  LONG signals:  {total_long}")
    print(f"  SHORT signals: {total_short}")
    print(f"  Total:         {total_long + total_short}")
    print(f"\n  Wins:          {total_stats.wins}")
    print(f"  Losses:        {total_stats.losses}")
    print(f"  Still open:    {total_stats.open}")
    print(f"  Win Rate:      {total_stats.win_rate:.1f}%")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Crypto Trading Bot")
    parser.add_argument("--loop", action="store_true", help="Run in continuous loop")
    parser.add_argument("--interval", type=int, default=60, help="Loop interval (seconds)")
    parser.add_argument("--backtest", action="store_true", help="Generate backtest charts for all watchlist symbols")
    parser.add_argument("symbols", nargs="*", help="Symbols to backtest (default: all watchlist)")
    args = parser.parse_args()

    if args.backtest:
        run_backtest(args.symbols or None)
    else:
        main(loop=args.loop, interval_seconds=args.interval)
