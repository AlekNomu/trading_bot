# CryptoBot – Algorithmic Trading Bot (Paper Mode)

Modular algorithmic trading bot for crypto futures (Binance). Scans 27 USDT pairs on the 1h timeframe, combines strategy signals into a conviction score, and opens simulated positions when confidence is high enough.

**Paper trading mode only – no real orders are placed.**

---

## Installation

```bash
# 1. Clone / extract the project
cd trading_bot

# 2. Virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -e .

# 4. Configuration (API keys)
cp .env.example .env
# → Fill in BINANCE_API_KEY and BINANCE_SECRET in .env
```

---

## Usage

```bash
# Single scan cycle
python engine.py

# Continuous mode (scan every 60 s)
python engine.py --loop

# Custom interval (e.g. every 5 minutes)
python engine.py --loop --interval 300
```

Charts are generated in `charts/`. Logs go to `trading_bot.log` and the console. Trade history is persisted in `trades.db`.

---

## Tests

```bash
# Run all tests
pytest tests/

# Run a specific test file
pytest tests/test_risk_manager.py

# Run a specific test class or method
pytest tests/test_risk_manager.py::TestPartialTakeProfit
pytest tests/test_risk_manager.py::TestPartialTakeProfit::test_tp1_partial_close

# Verbose output
pytest tests/ -v
```

---

## Strategies

| # | Name | Style | Timeframe |
|---|------|-------|-----------|
| 1 | Divergence OBOS | Mean-reversion scalp | 1h |
| 2 | Monday Range Sweep | Liquidity sweep / ICT | 1h |
| 3 | Fib Confluence | Swing confirmation | 1h |
| 4 | Multi-Market Scanner | Algorithmic scanning | 1h |
| 5 | Statistical Limits | Quant mean-reversion (z-score) | 1h |
| 6 | Bollinger Breakout | Multi-setup BB strategy | 1h |

Each strategy independently sets `SignalStrength` (WEAK / MODERATE / STRONG) based on its own internal criteria. The cross-strategy combination is handled by the score aggregator, not inside the strategies.

---

## Signal Scoring

Strategies produce signals independently. `ScoreAggregator` (`core/scoring.py`) combines them into a single conviction score per symbol (0–100).

### Score calculation

Each strategy contributes points based on its signal strength:

| Strength | Points (default) |
|----------|-----------------|
| STRONG | 40 |
| MODERATE | 30 |
| WEAK | 10 |

Rules applied in order:
1. **Direction conflict** on the same symbol → symbol skipped entirely.
2. **One contribution per strategy** — if a strategy fires multiple signals, only the strongest counts.
3. **Minimum 2 strategies** must contribute — a single strategy can never trigger a trade alone.
4. **Score capped at 100**.
5. **Weekend penalty** — score multiplied by `SCORING.weekend_factor` (default 0.5) on Saturday and Sunday.
6. **Thresholds**: `score > 60` → BUY, `score > 80` → STRONG BUY, otherwise no trade.

### Example combinations (weekday)

| Combination | Score | Result |
|---|---|---|
| 1× STRONG | 40 | No trade |
| 2× MODERATE | 60 | No trade |
| STRONG + MODERATE | 70 | BUY |
| 2× STRONG | 80 | BUY |
| 2× STRONG (weekend) | 40 | No trade |

The same `ScoreAggregator` is used by both the live engine and the backtest chart (passing the candle's historical timestamp so weekend detection is accurate in replay).

---

## BTC Market Regime Filter

Before taking altcoin trades, the bot analyses BTC/USDT to avoid counter-trend entries during strong BTC moves.

| Regime | Allowed altcoin trades |
|--------|------------------------|
| STRONG_BULLISH | LONG only |
| BULLISH | Prefer LONG, avoid SHORT |
| NEUTRAL | Both directions |
| BEARISH | Prefer SHORT, avoid LONG |
| STRONG_BEARISH | SHORT only |

BTC/USDT trades are never filtered by this rule.

---

## Risk Management

### Position sizing

Sizing is **risk-based fractional**: `quantity = (equity × risk%) / risk_distance`.

The notional is then capped to the remaining exposure budget (`max_total_exposure − used_margin`) so the portfolio never exceeds its total exposure limit even after partial TP exits free up margin.

| Parameter | Default |
|-----------|---------|
| Max risk per trade | 1% of equity |
| Max total exposure | 30% of equity |
| Max simultaneous positions | 3 |
| Minimum R:R ratio | 2.0 |

### Dynamic position limit

Each losing trade closed today reduces the maximum number of new positions that can be opened for the rest of the day:

`effective_max = max_open_positions − daily_losses`

The strategy scan is skipped entirely once no capacity remains.

### Take-profit scale-out

Each trade has 3 take-profit levels calculated as a percentage of the reward distance:

| Level | % of reward | Close % | Action |
|-------|-------------|---------|--------|
| TP1 | 50% | 50% | Close half + move SL to breakeven |
| TP2 | 75% | 25% | Close quarter |
| TP3 | 100% | 25% | Close remaining |

After TP1 the trade is risk-free (SL at entry). A trade is counted as a **win** if it closed in profit **or** if TP1 was hit (partial profit already banked).

### Circuit breakers

| Parameter | Default |
|-----------|---------|
| Trailing stop activation | +1.5% unrealised profit |
| Max daily drawdown | 3% → halt new trades |
| Max consecutive losses | 3 → halt new trades |

---

## Persistence

All trades are automatically saved to `trades.db` (SQLite). On restart, the bot recovers:

- Open positions (resumed without re-entering)
- Full closed trade history (win rate, equity baseline)
- Equity from the last recorded snapshot
- Daily loss count (for the dynamic position limit)

No configuration is required — the database is created automatically on first run.

---

## Notifications

The bot uses a `Notifier` dispatcher (`utils/notifier.py`). Notification channels are registered as callbacks at startup — adding a new channel (Telegram, email, etc.) requires no changes to the trading cycle.

### Discord (optional)

1. Create a webhook: *Discord Server Settings → Integrations → Webhooks → New Webhook → Copy URL*
2. Add to `.env`:

```bash
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

3. Restart the bot — signals and trade closures are sent automatically.

---

## Switching to Live Trading (future)

1. Set `EXCHANGE_TESTNET = False` in `config.py`.
2. Replace simulated `open_trade` / `close_trade` calls in `engine.py` with real CCXT orders.
3. Test first on the Binance testnet with small amounts.

> **Warning**: the current version places **no real orders**. All logic is simulated and logged.

---

## License

MIT — see LICENSE for details.
