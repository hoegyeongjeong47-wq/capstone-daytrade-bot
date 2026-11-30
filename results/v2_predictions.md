# v2 pre-registered predictions

**Recorded:** 2026-12-01 (KST), before v2's first live session (Dec 1 ET). The commit time of this file is the record.
**Evaluation period:** 2026-12-01 to 2026-12-22 (US trading days, 16 sessions).
**Data used to score:** `daytrade_live_trades.csv` rows with `version = v2-capstone` (exported with `results/export_trades.py`), and a fresh yfinance 5-min download for the re-backtest.
**Rule:** these thresholds will not be changed after this commit. A prediction that cannot be tested (e.g. no fills) is reported as "not testable", not as met.

## Live behaviour

| # | Prediction | How it is scored | Basis |
|---|---|---|---|
| P1 | v2 makes **2 to 4** entries in the 16 sessions | Count of v2 BUY rows | Replaying v2 rules on the 60-day data: 10 entries (≈2.7 per 16 days, median 3 per 16-day window). `model/v2_signal_frequency.py` |
| P2 | **No stop-loss exit is worse than −4.5%** (−3.5% stop plus 1 pp slippage allowance) | Minimum `pnl_pct` over v2 exits with reason STOP_LOSS | v2 removed $1–5 stocks and the penny-stock exception, the source of the −10.4% and −5.2% v1 stops |
| P3 | **No session loses more than 3%** of starting capital | Sum of v2 `pnl_usd` per ET date ÷ capital at the start of the period | 2 trades/day, 49% sizing, −3.5% stop, −3% daily loss limit |
| P4 | **Mean slippage is under 0.3% per side** | Mean of v2 `slippage_pct` (buys: fill vs signal price; sells: fill vs trigger price; positive = worse) | Only liquid stocks ≥ $5 remain |
| P5 | **Every v2 position is closed on the day it was opened** | Entry date = exit date for every v2 round trip | 14:50 ET forced close; token fix in `client.py` (the v1 weekend carry came from failed exits) |
| P6 | **Total v2 P&L is between −5% and +5%** of starting capital | Sum of v2 `pnl_usd` ÷ starting capital | Monte Carlo of the reduced-trading setting: median −1.4%, MDD median −2.0% |

## Re-backtest on new data (Dec 1–22, never used for design)

| # | Prediction | How it is scored |
|---|---|---|
| P7 | Replaying the **v1** rules over Dec 1–22 loses money after costs | v1 replay, total net return < 0 (0.05% slippage per side, same simulator as `research/dt/sim.py`) |
| P8 | Replaying the **v2** rules over the same period loses **less than v1** (or gains) | v2 total net return > v1 total net return |

## What would count against the redesign
- P2 fails: the liquidity filter did not stop large stop-loss slippage.
- P5 fails: the operational fixes did not prevent positions from carrying over.
- P8 fails: on new data, the v2 rules were no better than v1.
