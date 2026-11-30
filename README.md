# Is There an Edge? — Retail Intraday Trading Bot (Capstone)

Interactive Data Science Capstone Design, Final Project (custom).

A live US-equity day-trading bot on the Toss Securities Open API, built with free 5-minute data (yfinance). The project tests whether the bot's entry rule has a real edge, redesigns the bot around risk control, and records live execution data.

## Contents

| Path | What it is |
|---|---|
| `bot/daytrade.py` | The bot, version `v2-capstone`. It scans every 5 min, watches open positions every 5 s, and logs slippage, market regime and 5-min bar archives |
| `bot/client.py` | Minimal Toss Securities Open API client (OAuth2, prices, orders, holdings) |
| `bot/test_daytrade.py` | Unit tests for order and position edge cases (`python test_daytrade.py`) |
| `research/` | Offline backtests of v1: simulator, 24,000-config search, Monte Carlo (63,248 scenarios), new entry-logic attempts. Summary in `research/REPORT.md` (Korean) |
| `results/live_trades_public.csv` | Every live trade: ticker, prices, % P&L, entry/exit reason (no quantities or dollar amounts). Made with `results/export_trades.py`. v1 = Nov 23–30, v2 = from Dec 1 |
| `debate/` | Claude × Gemini cross-debate experiments: Gemini's dip-reversal proposal and four documented anomalies, each tested on design and holdout splits (`*_results.txt`) |

## Key results

- v1 backtest (60 days, 5-min bars): **−13.1%**, 180 trades, 34% win rate.
- Parameter search: the top-100 configurations had a holdout median of −4.7%, worse than random configurations (−1.8%).
- Intraday candidates did not survive a 0.2% round-trip cost. IBS and turn-of-month effects were weak and not significant in the design period.
- v2 changes: no bear-market penny-stock exception, minimum price $5, ETFs/ETNs excluded, 2 trades per day, volume ×3.

## Run

```bash
pip install -r requirements.txt
cp .env.example bot/.env   # fill in your own Toss API credentials; keep TRADING_MODE=paper to test
cd bot && python daytrade.py
```

Data files (`*.pkl`, `*.jsonl`), runtime state, trade logs and `.env` are not included. The research scripts rebuild data with `research/dt/fetch.py` (yfinance gives only the last 60 days of 5-min data).

> Educational project. Not investment advice.
