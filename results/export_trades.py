"""
Export the bot's private trade log to a public, shareable CSV.
Keeps: time, version, symbol, side, prices, % P&L, exit reason, logged slippage.
Drops: quantity, dollar amounts, stop/target internals.

Usage: python export_trades.py <path/to/daytrade_live_trades.csv> [out.csv]
"""
import sys
import pandas as pd

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "live_trades_public.csv"

t = pd.read_csv(src, encoding="utf-8-sig")
# Older v1 rows stored the KST time in the `timestamp_et` column; newer rows use `timestamp_kst`.
t["logged_time_kst"] = t.get("timestamp_kst").fillna(t.get("timestamp_et")) if "timestamp_et" in t else t["timestamp_kst"]
if "version" not in t:
    t["version"] = ""
t["version"] = t["version"].fillna("").replace("", "v1")

cols = ["logged_time_kst", "version", "symbol", "side", "entry_price", "exit_price", "pnl_pct", "reason",
        "signal_price", "slippage_pct", "market_bullish", "qqq_vwap_gap_pct"]
pub = t[[c for c in cols if c in t]].rename(columns={"reason": "entry_or_exit_reason"})
pub.to_csv(out, index=False, encoding="utf-8")
print(f"wrote {out}: {len(pub)} rows")
