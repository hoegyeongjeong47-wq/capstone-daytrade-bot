"""
Edge candidates from Claude x Gemini debate (round 3). Gemini's exact rules.
Split: first 2/3 of each sample = design, last 1/3 = holdout (looked at once). Cost 0.10%/side.
1) Intraday momentum: QQQ 1h bars (~730d). First bar (09:30-10:30) ret >= +0.5% -> buy last bar
   open (15:30; 1h bars have no 15:00 bar) -> close 16:00.
2) SPY gap-down: prev close > SMA200, open <= prev close * 0.99 -> buy open, sell close.
3) QQQ IBS: close > SMA200 and IBS < 0.2 -> buy close; exit at close when close > prior day's
   high or after 3 days.
4) Turn of month: SPY close > SMA200 at entry; buy close of (last trading day - 4), sell close of
   3rd trading day of next month.
"""
import numpy as np
import pandas as pd
import yfinance as yf

COST = 0.001


def net(gross):
    return (1 + gross) * (1 - COST) / (1 + COST) - 1


def report(name, tr, start, end, days_held=None):
    """tr: Series of net trade returns indexed by entry date."""
    cut = start + (end - start) * 2 / 3
    print(f"\n### {name}   (holdout from {cut.date()})")
    for lab, t in [("design", tr[tr.index < cut]), ("holdout", tr[tr.index >= cut])]:
        if len(t) == 0:
            print(f"  {lab:8s} no trades"); continue
        w = t > 0
        pf = t[w].sum() / -t[~w].sum() if (~w).any() else np.inf
        yrs = ((cut - start) if lab == "design" else (end - cut)).days / 365.25
        tot = (1 + t).prod() - 1
        tstat = t.mean() / t.std(ddof=1) * np.sqrt(len(t)) if len(t) > 1 else np.nan
        print(f"  {lab:8s} n={len(t):4d} ({len(t)/yrs:5.1f}/yr)  avg {t.mean():+.3%}  win {w.mean():4.0%}  "
              f"PF {pf:4.2f}  t={tstat:+5.2f}  total {tot:+8.1%}  CAGR {(1+tot)**(1/yrs)-1:+6.1%}")
    return cut


def daily(sym):
    d = yf.download(sym, start="2000-01-01", auto_adjust=True, progress=False)
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    d["SMA200"] = d.Close.rolling(200).mean()
    return d.dropna()


def t1_intraday_momentum():
    h = yf.download("QQQ", period="730d", interval="1h", auto_adjust=True, progress=False)
    h.columns = [c[0] if isinstance(c, tuple) else c for c in h.columns]
    h.index = h.index.tz_convert("America/New_York")
    h = h[(h.index.time >= pd.Timestamp("09:30").time()) & (h.index.time < pd.Timestamp("16:00").time())]
    rows = {}
    for day, g in h.groupby(h.index.date):
        first = g[g.index.time == pd.Timestamp("09:30").time()]
        last = g[g.index.time == pd.Timestamp("15:30").time()]
        if len(first) and len(last):
            rows[pd.Timestamp(day)] = (first.Close.iloc[0] / first.Open.iloc[0] - 1,
                                       last.Close.iloc[0] / last.Open.iloc[0] - 1)
    df = pd.DataFrame(rows, index=["r1", "rlast"]).T
    start, end = df.index[0], df.index[-1]
    print(f"\n[QQQ 1h] {start.date()} ~ {end.date()}  ({len(df)} days)  "
          f"corr(first hr, last 30m) = {df.r1.corr(df.rlast):+.3f}")
    report("1) Intraday momentum, first hr >= +0.5%", net(df.rlast[df.r1 >= 0.005]), start, end)
    report("   variant: first hr > 0", net(df.rlast[df.r1 > 0]), start, end)
    report("   baseline: every day last 30m", net(df.rlast), start, end)


def t2_gap(d):
    prev_c = d.Close.shift(1)
    sig = (prev_c > d.SMA200.shift(1)) & (d.Open <= prev_c * 0.99)
    tr = net(d.Close / d.Open - 1)
    report("2) SPY gap-down >=1% above SMA200, open->close", tr[sig], d.index[0], d.index[-1])
    report("   baseline: every day open->close", tr, d.index[0], d.index[-1])


def t3_ibs(d):
    ibs = (d.Close - d.Low) / (d.High - d.Low).replace(0, np.nan)
    sig = (d.Close > d.SMA200) & (ibs < 0.2)
    out, i, idx = {}, 0, d.index
    c, hi = d.Close.values, d.High.values
    while i < len(d) - 1:
        if sig.iloc[i]:
            j = i + 1
            while j < len(d) - 1 and not (c[j] > hi[j - 1]) and j - i < 3:
                j += 1
            out[idx[i]] = net(c[j] / c[i] - 1)
            i = j            # no overlap; can re-enter on exit day's close next loop
            continue
        i += 1
    tr = pd.Series(out)
    report("3) QQQ IBS<0.2 above SMA200 (hold <=3d)", tr, d.index[0], d.index[-1])
    hold = d.Close.pct_change(3).shift(-3)
    report("   baseline: any day above SMA200, hold 3d", net(hold[d.Close > d.SMA200].dropna()), d.index[0], d.index[-1])


def t4_tom(d):
    m = d.index.to_period("M")
    out = {}
    months = m.unique()
    for k in range(len(months) - 1):
        cur = np.where(m == months[k])[0]
        nxt = np.where(m == months[k + 1])[0]
        if len(cur) < 5 or len(nxt) < 3:
            continue
        e, x = cur[-1] - 4, nxt[2]
        if d.Close.iloc[e] > d.SMA200.iloc[e]:
            out[d.index[e]] = net(d.Close.iloc[x] / d.Close.iloc[e] - 1)
    tr = pd.Series(out)
    report("4) SPY turn-of-month (T-4 close -> T+3 close)", tr, d.index[0], d.index[-1])
    hold = d.Close.pct_change(7).shift(-7)
    report("   baseline: random 7-day holds above SMA200", net(hold[d.Close > d.SMA200].dropna()), d.index[0], d.index[-1])


if __name__ == "__main__":
    t1_intraday_momentum()
    spy, qqq = daily("SPY"), daily("QQQ")
    print(f"\n[daily] SPY {spy.index[0].date()} ~ {spy.index[-1].date()}, QQQ {qqq.index[0].date()} ~ {qqq.index[-1].date()}")
    t2_gap(spy)
    t3_ibs(qqq)
    t4_tom(spy)
