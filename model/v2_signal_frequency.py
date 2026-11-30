"""How often would the v2 entry rules fire? Replays v2 conditions on the 60-day 5-min data.
Usage: .venv/Scripts/python model/v2_signal_frequency.py <bars5m.pkl>"""
import sys
import numpy as np
import pandas as pd

ETF = set("AGQ BITU BITX BOXX CONL ETHD ETHT ETHU GDXD GDXU GLD GPIQ GPIX JEPI JEPQ KORU MRNY MUU NVDL NVDY PSQ QLD QQQ "
          "QQQI QQQM SBIT SCHD SGOV SMH SOXL SOXS SOXX SPYI SPYM SPY SQQQ SSO SVIX TLT TQQQ TSLL UPRO USD UVIX VOO".split())
UNSURE = set("DRAM IQQ RAM SKHY SNXX SPCX".split())   # treated as ETF in the strict count


def feats(df):
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df[(df.index.time >= pd.Timestamp("09:30").time()) & (df.index.time < pd.Timestamp("16:00").time())].copy()
    d = df.index.date; g = df.groupby(d)
    tp = (df.High + df.Low + df.Close) / 3
    df["vwap"] = (tp * df.Volume).groupby(d).cumsum() / df.Volume.groupby(d).cumsum()
    df["open0"] = g.Open.transform("first")
    df["rhigh"] = g.High.transform(lambda s: s.shift(1).rolling(12, min_periods=3).max())
    df["rvol"] = g.Volume.transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    pc = df.Close.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["dvol"] = (df.Close * df.Volume).groupby(d).cumsum()
    df["end"] = (df.index + pd.Timedelta(minutes=5)).time
    df["date"] = d
    return df


def run(bars, vol_mult, min_price, excl, bear_exception, last_entry="11:00", max_day=2):
    q = feats(bars["QQQ"]); bull = (q.Close > q.vwap)
    sig = []
    for s, df in bars.items():
        if s in excl:
            continue
        f = feats(df)
        b = bull.reindex(f.index).fillna(False)
        win = (f.end >= pd.Timestamp("09:35").time()) & (f.end <= pd.Timestamp(last_entry).time())
        ret = f.Close / f.open0 - 1
        base = (win & (f.Close >= min_price) & (f.dvol >= 2e6) & (f.atr / f.Close <= 0.04) & (f.Close / f.vwap - 1 <= 0.05)
                & (f.Close > f.vwap) & (ret >= 0.02) & (f.Close > f.rhigh) & (f.Volume >= vol_mult * f.rvol))
        mkt = b | (bear_exception & ((f.Close < 5) | (ret >= 0.10)))
        hit = f[base & mkt]
        for day, grp in hit.groupby("date"):
            sig.append((day, s, grp.index[0]))
    sig = pd.DataFrame(sig, columns=["date", "sym", "ts"]).sort_values("ts")
    trades = sig.groupby("date").head(max_day)
    days = sorted(set(bull.index.date))
    per_day = trades.groupby("date").size().reindex(days, fill_value=0)
    return trades, per_day


bars = pd.read_pickle(sys.argv[1])
cases = {
    "v1 (as run before v2)": dict(vol_mult=1.5, min_price=1, excl=set(), bear_exception=True, max_day=5),
    "v2 (current settings)": dict(vol_mult=3.0, min_price=5, excl=ETF, bear_exception=False),
    "v2, strict ETF list": dict(vol_mult=3.0, min_price=5, excl=ETF | UNSURE, bear_exception=False),
    "v2 but volume x2": dict(vol_mult=2.0, min_price=5, excl=ETF, bear_exception=False),
}
for name, kw in cases.items():
    trades, per_day = run(bars, **kw)
    n_days = len(per_day)
    print(f"{name:24s} trades {len(trades):4d} in {n_days} days | per 16 days {len(trades)/n_days*16:5.1f} | "
          f"days with 0 trades {int((per_day==0).sum())}/{n_days} | longest zero streak "
          f"{max((len(list(g)) for k, g in __import__('itertools').groupby(per_day.values == 0) if k), default=0)} days")
    if name.startswith("v2 (current"):
        print("   symbols:", trades.sym.value_counts().head(12).to_dict())
        # chance of zero trades in a random 16-trading-day window
        z = [(per_day.values[i:i+16].sum() == 0) for i in range(n_days - 15)]
        print(f"   share of 16-day windows with zero trades: {np.mean(z):.0%}; median trades per 16-day window: "
              f"{np.median([per_day.values[i:i+16].sum() for i in range(n_days - 15)]):.0f}")
