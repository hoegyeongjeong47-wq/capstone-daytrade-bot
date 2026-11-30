"""
Gemini proposal: intraday dip reversal on TQQQ/SOXL/NVDA/TSLA (5m bars)
- Entry window 10:00-13:30 ET (signal bar close time)
- close <= VWAP*(1-DEV); RSI14 prev <= RSI_MAX and RSI rising; bullish bar; vol >= 1.2x prev-12 mean
- Enter next bar open; max 1 trade/day, 1 position (95% of equity)
- Stop -2% (intrabar, gap-aware), target = VWAP (of signal bar, updated each bar), force exit 15:45
- Same bar hits stop & target -> stop (conservative)
Usage: python -I dip_reversal.py <bars5m.pkl>
"""
import sys
import numpy as np
import pandas as pd

SYMS = ["TQQQ", "SOXL", "NVDA", "TSLA"]


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def prep(df):
    df = df.copy()
    df.columns = [c if isinstance(c, str) else c[0] for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df["date"] = df.index.date
    tp = (df.High + df.Low + df.Close) / 3
    df["VWAP"] = (tp * df.Volume).groupby(df.date).cumsum() / df.Volume.groupby(df.date).cumsum()
    df["RSI"] = rsi(df.Close)
    df["VAVG"] = df.Volume.shift(1).rolling(12).mean()
    df["end"] = df.index + pd.Timedelta(minutes=5)
    return df


def run(bars, dev=0.025, rsi_max=25, vmult=1.2, stop=0.02, cost=0.0015, eq0=100.0):
    data = {s: prep(bars[s]) for s in SYMS if s in bars}
    days = sorted(set().union(*[set(d.date) for d in data.values()]))
    eq, trades = eq0, []
    for day in days:
        # collect signals
        sigs = []
        for s, df in data.items():
            d = df[df.date == day]
            if len(d) < 20:
                continue
            for i in range(1, len(d) - 1):
                r = d.iloc[i]
                t = r.end.time()
                if not (pd.Timestamp("10:00").time() <= t <= pd.Timestamp("13:30").time()):
                    continue
                p = d.iloc[i - 1]
                if (r.Close <= r.VWAP * (1 - dev) and p.RSI <= rsi_max and r.RSI > p.RSI
                        and r.Close > r.Open and r.Volume >= vmult * r.VAVG):
                    sigs.append((d.index[i], s, i, r.Close / r.VWAP - 1))
                    break
        if not sigs:
            continue
        sigs.sort(key=lambda x: (x[0], x[3]))       # earliest, then deepest dip
        _, s, i, _ = sigs[0]
        d = data[s][data[s].date == day]
        entry = d.Open.iloc[i + 1]
        stop_px = entry * (1 - stop)
        exit_px, why = None, None
        for j in range(i + 1, len(d)):
            b = d.iloc[j]
            if b.end.time() > pd.Timestamp("15:45").time():
                exit_px, why = d.Close.iloc[j - 1], "EOD"
                break
            tgt = d.VWAP.iloc[j - 1]                 # known VWAP before this bar
            if b.Low <= stop_px:
                exit_px, why = min(stop_px, b.Open), "STOP"
                break
            if b.High >= tgt and tgt > entry:
                exit_px, why = max(tgt, b.Open), "VWAP"
                break
        if exit_px is None:
            exit_px, why = d.Close.iloc[-1], "EOD"
        ret = (exit_px / entry) * (1 - cost) / (1 + cost) - 1
        eq *= 1 + 0.95 * ret
        trades.append(dict(date=day, sym=s, entry=entry, exit=exit_px, ret=ret, why=why))
    return eq, pd.DataFrame(trades)


def summarize(label, eq, t, eq0=100.0):
    if t.empty:
        print(f"{label:38s} no trades"); return
    w = t.ret > 0
    pf = t.ret[w].sum() / -t.ret[~w].sum() if (~w).any() else np.inf
    curve = 100 * (1 + 0.95 * t.ret).cumprod()
    mdd = (curve / np.maximum.accumulate(np.r_[100, curve.values])[1:] - 1).min()
    print(f"{label:38s} ret {eq/eq0-1:+7.2%}  n={len(t):3d}  win {w.mean():4.0%}  "
          f"avg {t.ret.mean():+.2%}  PF {pf:4.2f}  MDD {mdd:+.1%}")


if __name__ == "__main__":
    bars = pd.read_pickle(sys.argv[1])
    days = sorted(set(bars["QQQ"].index.date))
    print(f"data {days[0]} ~ {days[-1]} ({len(days)} days)\n")

    print("== Gemini spec, cost sensitivity (per side, incl. commission) ==")
    for c in (0.0005, 0.0015, 0.0030):
        eq, t = run(bars, cost=c)
        summarize(f"cost {c:.2%}/side", eq, t)

    eq, t = run(bars)
    print("\nTrades (cost 0.15%/side):")
    if not t.empty:
        print(t.assign(ret=t.ret.map("{:+.2%}".format)).to_string(index=False))
        half = days[len(days) // 2]
        summarize("  1st half", 100 * (1 + 0.95 * t[t.date < half].ret).prod(), t[t.date < half])
        summarize("  2nd half", 100 * (1 + 0.95 * t[t.date >= half].ret).prod(), t[t.date >= half])
        print("\nby exit:", t.groupby("why").ret.agg(["count", "mean"]).to_string())

    print("\n== Neighbourhood robustness (cost 0.15%) ==")
    for dev in (0.015, 0.02, 0.025, 0.03):
        for rm in (25, 30):
            eq, t = run(bars, dev=dev, rsi_max=rm)
            summarize(f"dev {dev:.1%} rsi<={rm}", eq, t)
