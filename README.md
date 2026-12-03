<p align="center">
  <img src="docs/diagrams/banner.svg" alt="CryptoBot: algorithmic crypto futures trading simulator" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="Exchange" src="https://img.shields.io/badge/exchange-Binance%20Futures-F0B90B?logo=binance&logoColor=white">
  <img alt="Mode" src="https://img.shields.io/badge/mode-paper%20trading-26a69a">
  <a href="https://github.com/AlekNomu/trading_bot/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/AlekNomu/trading_bot/actions/workflows/tests.yml/badge.svg?branch=develop"></a>
</p>

**CryptoBot** watches 27 USDT pairs on Binance on the 1-hour timeframe. Eight independent strategies look for setups, and a scoring engine combines their opinions into a single **conviction score from 0 to 100**. A trade is only simulated when at least two strategies agree, the score clears the threshold, BTC's trend allows it, and every risk gate passes.

> [!IMPORTANT]
> **This is a simulator, not a live trading system.** No orders are ever sent to the exchange. Fills are at signal price, and slippage, fees and funding are not modelled. Live market data is read-only.

---

## Contents

- [What it looks like](#what-it-looks-like)
- [How one cycle works](#how-one-cycle-works)
- [Strategies](#strategies)
- [Conviction scoring](#conviction-scoring)
- [BTC regime filter](#btc-regime-filter)
- [Risk management](#risk-management)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Roadmap and limitations](#roadmap-and-limitations)

---

## What it looks like

Every chart below is produced by the bot itself and written to `charts/`.

### Backtest replay

`python engine.py --backtest` replays the strategy stack candle by candle over the last 500 hours. At each step the strategies only see data up to that candle, so there is no look-ahead bias. ▲ marks a long signal that passed scoring, ▼ a short.

<p align="center"><img src="docs/images/backtest-replay.png" alt="Backtest signal replay on BTC/USDT" width="100%"></p>

### Signal review

When a signal is accepted, the bot renders the setup: entry (yellow), stop-loss zone (red), take-profit zone (teal), the EMA stack, volume and RSI. The same image is attached to the Discord notification.

<p align="center"><img src="docs/images/signal-review.png" alt="Signal review chart for an accepted ETH/USDT long" width="100%"></p>

<details>
<summary><b>More charts: technical analysis and performance dashboard</b></summary>

<br>

**Technical analysis:** candles with EMA 20/50/200 and Bollinger Bands, plus volume, RSI and MACD panels.

<p align="center"><img src="docs/images/technical-analysis.png" alt="BTC/USDT technical analysis chart" width="100%"></p>

**Performance dashboard:** equity curve with drawdown shading, P&L distribution, win rate by strategy, and P&L by side. Shown here from an early paper-trading session with only a few trades.

<p align="center"><img src="docs/images/performance-dashboard.png" alt="Portfolio performance dashboard" width="100%"></p>

</details>

---

## How one cycle works

Each run of `run_cycle()` goes through the whole pipeline. If the portfolio has no capacity left, the strategy scan is skipped, but open trades are still managed.

<p align="center"><img src="docs/diagrams/pipeline.svg" alt="Trading cycle pipeline" width="100%"></p>

---

## Strategies

Every strategy is stateless. It receives the enriched OHLCV dataframe and returns signals tagged **WEAK**, **MODERATE** or **STRONG** according to its own internal criteria. Combining strategies is the scoring engine's job, not theirs.

| #   | Strategy                   | Idea                                                                                           | Style                       |
| --- | -------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------- |
| 1   | **Divergence OBOS**        | RSI divergence while price is overbought or oversold                                           | Mean reversion              |
| 2   | **Monday Range Sweep**     | Monday's high and low act as liquidity pools: trade the reversal after a stop hunt beyond them | Liquidity sweep (SMC / ICT) |
| 3   | **Fib Confluence**         | RSI divergence, a 38.2 % / 61.8 % Fibonacci level and market structure must line up            | Swing confirmation          |
| 4   | **Multi-Market Scanner**   | Several momentum indicators align at the same time, amplified by volume spikes                 | Momentum scan               |
| 5   | **Statistical Limits**     | Historical price distribution (z-score) defines high-probability reversion zones               | Quant mean reversion        |
| 6   | **Bollinger Multi-Setup**  | Three setups: squeeze breakout, mean reversion, riding the bands                               | Volatility / trend          |
| 7   | **Shrink Volume Pullback** | Low-volume pullback to an EMA support inside a trend, filtered by EMA 200                      | Trend continuation          |
| 8   | **Range Trading**          | Bounces between Bollinger Bands in a confirmed range (BTC and ETH only)                        | Range mean reversion        |

All indicators (RSI, MACD, Bollinger Bands, ATR, EMA 9/20/50/200, Fibonacci levels, volume ratios) are computed once in `core/indicators.py`, never inside a strategy.

---

## Conviction scoring

`ScoreAggregator` (`core/scoring.py`) turns every strategy's opinion on a symbol into a single number.

<p align="center"><img src="docs/diagrams/scoring.svg" alt="Scoring examples against BUY and STRONG BUY thresholds" width="100%"></p>

The rules are applied in this order:

1. **Direction conflict.** If one strategy says long and another says short on the same symbol, the symbol is skipped.
2. **One vote per strategy.** If a strategy fires several signals, only its strongest one counts.
3. **At least 2 strategies.** A single strategy can never trigger a trade on its own.
4. **Cap at 100.**
5. **Time adjustment.** The score is multiplied by **0.6 on weekends** (thinner liquidity) and by **1.2 during the US equity session**, 09:30–16:00 New York time, on weekdays.
6. **Thresholds.** A score **> 60** gives a **BUY**, **> 80** a **STRONG BUY**. Anything else is discarded.

The live engine and the backtest replay use the same aggregator. In replay, the candle's own timestamp is passed in, so weekend and session detection match history rather than wall-clock time.

---

## BTC regime filter

Altcoins tend to follow Bitcoin. Before trading an altcoin, the bot classifies BTC/USDT's regime from its EMA trend and RSI, and refuses trades that fight it.

| BTC regime     | Altcoin longs | Altcoin shorts |
| -------------- | :-----------: | :------------: |
| STRONG_BULLISH |      Yes      |       No       |
| BULLISH        |      Yes      |       No       |
| NEUTRAL        |      Yes      |      Yes       |
| BEARISH        |      No       |      Yes       |
| STRONG_BEARISH |      No       |      Yes       |

BTC/USDT's own signals are never filtered.

---

## Risk management

### Gates

A scored signal must clear every gate, in order. The first one that fails rejects it.

<p align="center"><img src="docs/diagrams/risk-gates.svg" alt="Ordered risk gates" width="100%"></p>

### Position sizing

Sizing is risk-based: a stop-loss hit always costs **1 % of equity**, whatever the stop distance.

```
quantity = (equity × 1 %) / |entry − stop_loss|
```

The only cap on notional is the remaining exposure budget (`30 % of equity − margin in use`). Margin in use is computed from the *remaining* quantity, so partial exits free budget immediately.

### Trade lifecycle

<p align="center"><img src="docs/diagrams/trade-lifecycle.svg" alt="Take-profit scale-out and stop management" width="100%"></p>

| Level | Distance (% of reward) | Position closed | Then                    |
| ----- | :--------------------: | :-------------: | ----------------------- |
| TP1   |          50 %          |      50 %       | Stop moved to breakeven |
| TP2   |          75 %          |      25 %       | n/a                     |
| TP3   |         100 %          |      25 %       | Trade closed            |

### Circuit breakers

| Trigger            | Default                              | Effect                                |
| ------------------ | ------------------------------------ | ------------------------------------- |
| Daily drawdown     | −3 %                                 | No new trades for the rest of the day |
| Consecutive losses | 3                                    | No new trades for the rest of the day |
| Trailing stop      | +1.5 % unrealised profit, before TP1 | Locks in profit                       |
| Signal cooldown    | 12 h per symbol                      | Avoids re-entering the same move      |

### Persistence

Every trade is stored in `trades.db` (SQLite) when it opens, at each partial take-profit and when it closes. On restart, the bot restores open positions, trade history, equity (from the last closed trade's snapshot), win/loss counters and today's loss count.

---

## Getting started

### Requirements

- Python **3.11+**
- Optional: Binance API keys. Public market data works without them, and if the exchange can't be reached the fetcher falls back to synthetic data.

### Install

```bash
git clone https://github.com/AlekNomu/trading_bot.git
cd trading_bot

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -e .

cp .env.example .env              # then fill in what you need
```

### Run

```bash
python engine.py                          # one scan cycle
python engine.py --loop                   # scan continuously (every 60 s)
python engine.py --loop --interval 300    # scan every 5 minutes

python engine.py --backtest               # replay signals on the whole watchlist
python engine.py --backtest BTC/USDT ETH/USDT
```

Output:

| Output        | Location                    |
| ------------- | --------------------------- |
| Charts        | `charts/`                   |
| Logs          | console + `trading_bot.log` |
| Trade history | `trades.db`                 |

### Discord notifications (optional)

1. In Discord: *Server Settings → Integrations → Webhooks → New Webhook → Copy URL*.
2. Add it to `.env`:
   ```bash
   DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
   ```
3. Restart the bot. Accepted signals (with their chart), take-profit hits and closed trades are posted automatically.

Notifications go through a small fan-out dispatcher (`utils/notifier.py`). To add Telegram, email or another channel, register a new listener. The trading cycle doesn't change.

---

## Configuration

Every tunable parameter lives in [`config.py`](config.py), grouped in three dataclasses:

| Instance     | Covers                                | Examples                                                                 |
| ------------ | ------------------------------------- | ------------------------------------------------------------------------ |
| `RISK`       | Sizing, gates, drawdown limits, TP/SL | `max_risk_per_trade_pct=1.0`, `max_open_positions=3`, `min_rr_ratio=2.0` |
| `SCORING`    | Points, thresholds, time factors      | `score_strong=40`, `buy_threshold=60`, `weekend_factor=0.6`              |
| `INDICATORS` | Indicator periods and thresholds      | `rsi_period=14`, `bb_std=2.0`, `ema_periods=[9, 20, 50, 200]`            |

The watchlist (`WATCHLIST`), the simulated starting capital (`RISK.initial_capital`, 1 000 USDT) and the database path (`TRADES_DB_PATH`) are set there too.

---

### Adding a strategy

1. Create `strategies/my_strategy.py`, subclass `BaseStrategy`, set `name = "my_strategy"`.
2. Implement `generate_signals(symbol, df) -> List[Signal]`, using only columns produced by `add_all_indicators`.
3. Set `SignalStrength` from the strategy's own conviction, not from confluence.
4. Register it in `strategies/__init__.py::create_strategies()`. The engine and the backtest both pick it up from there.
5. Add tests in `tests/`.

---

## Tests

The suite uses synthetic OHLCV data and mocks the exchange, so it makes no network calls.

```bash
pytest tests/                                            # everything
pytest tests/test_risk_manager.py -v                     # one module
pytest tests/test_risk_manager.py::TestPartialTakeProfit # one class
```

Coverage includes models, indicators, scoring (thresholds, weekend, US session), risk gates and sizing, partial take-profits, state recovery, SQLite round-trips, the data fetcher, every strategy, the BTC regime filter and notifier isolation.

---

> [!WARNING]
> This project is for education and research. Nothing here is financial advice. Past signals, in replay or in simulation, say nothing about future results.
