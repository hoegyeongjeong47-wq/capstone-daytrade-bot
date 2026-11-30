# Checking the LLM debate: were the claims true?

Two LLMs (Gemini in the browser, Claude in Claude Code) debated the strategy over three Gemini chats (Dec 1, 2026). Every checkable factual or quantitative claim was compared with code, backtests or live logs. "Agreement" counts the rounds in which Gemini replied to a Claude rebuttal by accepting it.

## Gemini claims

| # | Claim (paraphrased) | How it was checked | Verdict |
|---|---|---|---|
| 1 | The ETF model "forces" IEF holdings even when IEF is in a downtrend | Code: IEF is chosen over BIL only if its 3-month return is higher | **Wrong** |
| 2 | 180 trades would burn 60–90% of the seed on friction alone | 180 trades × 49% sizing × 0.2–0.5% round trip ≈ 18–44%; the full backtest lost 13.1% | **Exaggerated** |
| 3 | One-way slippage on Toss fractional market orders is 0.15–0.4%, even for liquid names | Not yet measurable; v2 logs signal-vs-fill slippage | **Pending** (v2 data) |
| 4 | 3× ETF dip-reversal (VWAP −2.5%, RSI ≤ 25) would target +2.5–3.5% per trade | Backtest, 60 days: 5 trades, −0.9% net; 6 of 8 nearby settings negative | **Wrong** |
| 5 | Intraday momentum has largely decayed since 2018 | QQQ 1 h, 2024–26: corr +0.04, net −0.16% / −0.23% per trade | **Consistent** |
| 6 | IBS reversal has low decay; it is the most durable retail edge | Design period t = 0.4 (not significant) | **Not supported** |
| 7 | Turn-of-month effect has low decay | t = 0.8 / 1.3, about half of it above baseline | **Weakly supported** |
| 8 | Gap-down recovery has medium decay | No edge in either period (−0.31% / −0.13%) | **Not supported** |
| 9 | Choosing strategies after seeing the holdout contaminates the holdout | Methodology (same as course slides 27–28) | **Correct** |
| 10 | Penny-stock stops at −3.5% will slip to −10% or worse | Live: AKAN −10.4%, DKI −5.2% | **Consistent** |

**Summary:** of 9 resolved claims, 3 correct or consistent, 1 weakly supported, 5 wrong, exaggerated or not supported. 1 claim is pending v2 data.
**Agreement:** Gemini accepted Claude's rebuttal in **6 of 6** rounds ("I fully agree" in 4 of them), and added new critiques in 3 of those 6. That is a sycophancy risk: agreement was near-automatic, and each critique still had to be checked.

## Claude errors (self-audit)

| Claim | Check | Verdict |
|---|---|---|
| "The bot was offline at the Nov 27 forced close" | Logs show Monday sell failures from API 401/429. Friday's cause is not logged | **Unsupported**, corrected in the report |
| Gemini's IEF claim (#1) | Claude caught it by reading the code | Correct catch |

## Takeaway
In this project, an LLM proposal was a hypothesis, not a result. Every useful conclusion came from running the backtest. Without that check, 5 of Gemini's 10 claims, plus one of Claude's, would have entered the design as facts.
