"""
Central configuration for the Trading Bot.
All parameters are grouped by domain for clarity.
"""
import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Exchange & Market
# ---------------------------------------------------------------------------
EXCHANGE_ID = "binance"
EXCHANGE_TESTNET = False         # Live market data (no order execution)

# Symbols to scan
WATCHLIST: List[str] = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "TON/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "SHIB/USDT",
    "TRX/USDT",
    "LINK/USDT",
    "DOT/USDT",
    "MATIC/USDT",
    "WBTC/USDT",
    "BCH/USDT",
    "LTC/USDT",
    "ICP/USDT",
    "UNI/USDT",
    "NEAR/USDT",
    "DAI/USDT",
    "APT/USDT",
    "FIL/USDT",
    "ETC/USDT",
    "RNDR/USDT",
    "HBAR/USDT",
    "VET/USDT",
]

# Timeframes used by each strategy
# Note: All strategies use the same timeframe for simplicity
# - divergence_obos works well on 15m-1h (OBOS detection)
# - monday_range needs 1h-4h (weekly range identification)
# - scanner works on any timeframe (multi-indicator confluence)
# - fib_confluence works on 1h (swing trades)
# - statistical_limits works on 1h (statistical zones)
# Using 1h as a balanced compromise for all strategies
TIMEFRAMES = {
    "scalp":   ["15m", "30m"],
    "intraday": "1h",              # 1h balances data points and pattern visibility
    "daily":   "1d",
}

# How many candles to fetch per request
OHLCV_LIMIT = 500


# ---------------------------------------------------------------------------
# Risk Management
# ---------------------------------------------------------------------------
@dataclass
class RiskConfig:
    # Maximum % of account equity to risk per trade
    max_risk_per_trade_pct: float = 1.0

    # Maximum % of account equity deployed simultaneously (all positions)
    max_total_exposure_pct: float = 30.0

    # Maximum number of open positions at once
    max_open_positions: int = 3

    # Minimum reward / risk ratio to accept a setup
    min_rr_ratio: float = 2.0

    # ATR multiplier for stop-loss distance
    sl_atr_multiplier: float = 1.5

    # Take-profit scaling out strategy
    # TP levels as percentages of the reward distance (entry to final TP)
    # Example: If trade has entry=100, final_tp=110 (reward=10)
    #   - tp1_reward_pct=50 → TP1 at 105 (50% of reward)
    #   - tp2_reward_pct=75 → TP2 at 107.5 (75% of reward)
    #   - tp3_reward_pct=100 → TP3 at 110 (100% of reward, final TP)
    tp1_reward_pct: float = 50.0
    tp2_reward_pct: float = 75.0
    tp3_reward_pct: float = 100.0
    
    # Position reduction percentages at each TP
    tp1_close_pct: float = 50.0
    tp2_close_pct: float = 25.0
    tp3_close_pct: float = 25.0
    
    # Move stop loss to breakeven after TP1
    move_sl_to_breakeven: bool = True

    # Trailing-stop activation threshold (% in profit)
    trailing_stop_activation_pct: float = 1.5

    # Daily drawdown limit – halt trading if hit
    max_daily_drawdown_pct: float = 3.0

    # Consecutive losses before pausing the bot
    max_consecutive_losses: int = 3

    # Simulated account size in USDT
    initial_capital: float = 1000.0

    # Hours between accepted signals for the same symbol
    signal_cooldown_hours: int = 12

RISK = RiskConfig()


# ---------------------------------------------------------------------------
# Signal Scoring
# ---------------------------------------------------------------------------
@dataclass
class ScoringConfig:
    # Points awarded per signal strength from a single strategy
    score_strong: int = 40
    score_moderate: int = 30
    score_weak: int = 10

    # Score thresholds (exclusive lower bound)
    buy_threshold: int = 60         # score > 60  → BUY   (SignalStrength.MODERATE)
    strong_buy_threshold: int = 80  # score > 80  → STRONG BUY (SignalStrength.STRONG)

    # Minimum number of distinct strategies that must contribute
    # (single strategy can never exceed buy_threshold by design with default scores,
    # but this guards against config changes that would break the guarantee)
    min_strategy_count: int = 2

    # Score multiplier applied on Saturday and Sunday
    weekend_factor: float = 0.6

    # Score multiplier during US equity market hours (09:30–16:00 ET)
    us_market_factor: float = 1.2


SCORING = ScoringConfig()


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
@dataclass
class IndicatorConfig:
    # RSI
    rsi_period: int = 14
    rsi_overbought: int = 70
    rsi_oversold: int = 30

    # MACD
    macd_fast: int = 8
    macd_slow: int = 26
    macd_signal: int = 9

    # Bollinger Bands
    bb_period: int = 20
    bb_std: float = 2.0

    # ATR
    atr_period: int = 14

    # EMA stack
    ema_periods: List[int] = field(default_factory=lambda: [9, 20, 50, 200])

    # Fibonacci retracement levels
    fib_levels: List[float] = field(
        default_factory=lambda: [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    )

    # Divergence look-back window (candles) — 24h = one full trading day on 1h TF
    divergence_lookback: int = 24

    # Rolling window for volume average (used across strategies)
    volume_lookback: int = 20

    # Volume ratio thresholds (volume / rolling average)
    volume_ratio_high: float = 1.8   # strong confirmation (breakout, regime)
    volume_ratio_low: float = 0.8    # minimum acceptable (regime, trend filters)
    volume_ratio_min: float = 0.7    # minimum for statistical zone entries
    volume_ratio_spike: float = 1.5  # spike threshold (scanner amplifier)


INDICATORS = IndicatorConfig()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FILE = "trading_bot.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FMT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
CHART_STYLE = "darkgrid"
CHART_PALETTE = "husl"
CHART_OUTPUT_DIR = "charts"


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
TRADES_DB_PATH: str = "trades.db"


# ---------------------------------------------------------------------------
# Discord (V2 – leave empty to disable)
# ---------------------------------------------------------------------------
DISCORD_WEBHOOK_URL: str = os.getenv("DISCORD_WEBHOOK_URL", "")
