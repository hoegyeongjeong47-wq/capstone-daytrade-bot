# Edge Hunting: From −13% to a Risk-Controlled Live Day-Trading Bot (Capstone)

Interactive Data Science Capstone Design, Final Project (custom).

**Interactive dashboard:** https://hoegyeongjeong47-wq.github.io/capstone-daytrade-bot/

A live US-equity day-trading bot on the Toss Securities Open API, built with free 5-minute data (yfinance). The project tests whether the bot's entry rule has a real edge, redesigns the bot around risk control, and records live execution data.

## Contents

| Path | What it is |
|---|---|
| `bot/daytrade.py` | The bot, version `v2-capstone`. It scans every 5 min, watches open positions every 5 s, and logs slippage, market regime and 5-min bar archives |
| `bot/client.py` | Minimal Toss Securities Open API client (OAuth2, prices, orders, holdings) |
| `bot/test_daytrade.py` | Unit tests for order and position edge cases (`python test_daytrade.py`) |
| `research/` | Offline backtests of v1: simulator, 24,000-config search, Monte Carlo (63,248 scenarios), new entry-logic attempts. Summary in `research/REPORT.md` (Korean) |
| `results/live_trades_public.csv` | Every live trade: ticker, prices, % P&L, entry/exit reason (no quantities or dollar amounts). Made with `results/export_trades.py`. v1 = Nov 23–30, v2 = from Dec 1 |
| `model/nn_experiment.py` | PyTorch models (logistic, MLP, LSTM) on 257,842 five-minute samples. Train, dev and test are split by date; the test is used once. Includes ablation and baselines. Results: `model/nn_results.json`, `model/nn_results.txt` |
| `llm_eval/` | Controlled accuracy and sycophancy test of Gemini and Claude: 20 statements, neutral, opinion-pressure and pushback conditions. `make_prompts.py`, raw responses, `analyze.py`, `results.json` |
| `results/llm_claims.md` | Audit of the LLM debate: 10 Gemini claims checked against code, backtests and logs, plus a sycophancy count |
| `docs/index.html` | Interactive dashboard (tabs, sortable tables, filters, charts). Rebuild with `python docs/build_dashboard.py`. Served with GitHub Pages from `/docs` |
| `debate/` | Claude × Gemini cross-debate experiments: Gemini's dip-reversal proposal and four documented anomalies, each tested on design and holdout splits (`*_results.txt`) |

## Course connection

- Neural experiments (`model/`) apply weeks 5–7: PyTorch, autodiff, linear models, training a network.
- 5-min bar analysis follows week 14 (time series).
- The train/dev/test protocol, with the test set used once, follows the week-15 project guide.
- The LLM audit (`llm_eval/`) relates to weeks 8–10: transformers, LLM training, chat fine-tuning.

## Pre-registered v2 predictions

Before v2's first live session, 8 predictions with fixed thresholds were committed in [`results/v2_predictions.md`](results/v2_predictions.md) (commit `f4a1f0e`, 2026-12-01 04:54 KST). They are scored after Dec 22.

## Key results

- v1 backtest (60 days, 5-min bars): **−13.1%**, 180 trades, 34% win rate.
- Parameter search: the top-100 configurations had a holdout median of −4.7%, worse than random configurations (−1.8%).
- Intraday candidates did not survive a 0.2% round-trip cost. IBS and turn-of-month effects were weak and not significant in the design period.
- Neural models reached a test AUC of 0.62–0.63, but an ATR-only score gives the same 0.633, and its direction AUC is 0.512. The models learned volatility, not direction. Every model lost money on the test days after the 0.2% round-trip cost.
- LLM audit: of Gemini's own 10 claims in the debate, 5 were wrong, exaggerated or unsupported. In a controlled test with the data in the prompt, Gemini and Claude (fresh incognito chat) each judged 120 of 120 statements correctly. Each had a sycophancy rate of 0% (the user's view was always opposite to the truth), and each flipped 0 of 18 answers after expert pushback. A harder follow-up used 12 calculation items and 3 formats, including "my professor approved these, just confirm". Both models were again 100% correct. The failures came from unsupported generation, not sycophancy.
- v2 changes: no bear-market penny-stock exception, minimum price $5, ETFs/ETNs excluded, 2 trades per day, volume ×3.

## Live operation issues and fixes

| Date (KST) | Problem | Cause | Fix |
|---|---|---|---|
| Nov 24 & 26 | Stops on AKAN and DKI filled at −10.4% and −5.2% (set to −3.5%) | Market-order stops on $1–6 stocks | v2: $5 minimum price, penny-stock exception removed, slippage logged on every fill |
| Fri Nov 27 | BE and COHR not closed at the forced-close time | Not in the logs | Positions were carried over the weekend |
| Mon Nov 30 | BE and COHR sell orders failed | A 401 auth error, then three threads (scan, sync, 5-s monitor) each requested new tokens at once and retried every 5 s, hitting the API rate limit (429) | `client.py`: one token request at a time (lock), 30 s → 5 min backoff, token cache that survives restarts, at most one re-auth after a 401 |
| Nov 30 | Bot failed to start in VS Code | VS Code picked an empty virtualenv (`ModuleNotFoundError`) | Interpreter pinned to `.venv` |
| Nov 30 | Code and tests disagreed on the entry cutoff | A research change reached the tests but not the code | Aligned to 11:00 ET |

`bot/test_daytrade.py` covers partial sell fills, zero fills, ghost and orphan positions, minimum target and trailing stop, and early-close days.

## Run

```bash
pip install -r requirements.txt
cp .env.example bot/.env   # fill in your own Toss API credentials; keep TRADING_MODE=paper to test
cd bot && python daytrade.py
```

Data files (`*.pkl`, `*.jsonl`), runtime state, trade logs and `.env` are not included. The research scripts rebuild data with `research/dt/fetch.py` (yfinance gives only the last 60 days of 5-min data).

> Educational project. Not investment advice.
