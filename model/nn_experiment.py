"""
Neural-network entry model vs. the rule-based bot (PyTorch, CPU).

Task: at each completed 5-min bar t (09:45-14:00 ET), predict whether entering at the open of bar t+1
and exiting at the close of bar t+6 (30 min) earns more than the round-trip cost (0.2%).

Split by trading day (no shuffling across time):
  train = first 36 days, dev = next 12 days (model/threshold selection), test = last 12 days (run once).

Models: logistic regression (linear), MLP (2x64), LSTM over the last 12 bars.
Ablation (MLP): feature groups price -> +volume -> +market(QQQ) -> +time-of-day.
Baselines on the same test days and the same 30-min hold: the v1 rule entry signal, and all bars.

Usage: .venv/Scripts/python model/nn_experiment.py <bars5m.pkl> [out_dir]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.set_num_threads(max(1, torch.get_num_threads()))
COST_RT = 0.002            # round-trip cost (0.1% per side)
HOLD = 6                   # bars (30 min)
SEQ = 12                   # LSTM lookback (1 hour)
EXCLUDE = {"QQQ"}          # market proxy, used as a feature only

GROUPS = {
    "price": ["r1", "r3", "r6", "r12", "ret_open", "vwap_gap", "atr_pct", "hi_gap", "lo_gap"],
    "volume": ["vol_ratio", "dvol_log"],
    "market": ["q_ret_open", "q_vwap_gap", "q_r6"],
    "time": ["tod"],
}
ALL_FEATS = sum(GROUPS.values(), [])


# ---------------------------------------------------------------- features
def bar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df = df[(df.index.time >= pd.Timestamp("09:30").time()) & (df.index.time < pd.Timestamp("16:00").time())]
    d = df.index.date
    g = df.groupby(d)
    c = df.Close
    out = pd.DataFrame(index=df.index)
    for k in (1, 3, 6, 12):
        out[f"r{k}"] = g.Close.pct_change(k)
    day_open = g.Open.transform("first")
    out["ret_open"] = c / day_open - 1
    tp = (df.High + df.Low + df.Close) / 3
    vwap = (tp * df.Volume).groupby(d).cumsum() / df.Volume.groupby(d).cumsum()
    out["vwap_gap"] = c / vwap - 1
    tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(), (df.Low - c.shift()).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.groupby(d).transform(lambda s: s.rolling(14, min_periods=3).mean()) / c
    out["hi_gap"] = c / g.High.transform(lambda s: s.shift(1).rolling(12, min_periods=3).max()) - 1
    out["lo_gap"] = c / g.Low.transform(lambda s: s.shift(1).rolling(12, min_periods=3).min()) - 1
    vavg = g.Volume.transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    out["vol_ratio"] = np.log1p(df.Volume / vavg.replace(0, np.nan))
    out["dvol_log"] = np.log1p((c * df.Volume).groupby(d).cumsum())
    out["tod"] = (df.index.hour * 60 + df.index.minute - 570) / 390.0
    # label: enter next bar open, exit close HOLD bars later, same day only
    nxt_open = g.Open.shift(-1)
    exit_close = g.Close.shift(-HOLD)
    out["fwd"] = exit_close / nxt_open - 1
    # v1 rule-based entry signal (same definition as the bot's original entry)
    out["v1_signal"] = ((out.vwap_gap > 0) & (out.ret_open >= 0.02) & (out.hi_gap > 0)
                        & (np.expm1(out.vol_ratio) >= 1.5) & (c >= 1.0) & (out.atr_pct <= 0.04)
                        & (out.vwap_gap <= 0.05)).astype(float)
    out["date"] = pd.to_datetime(pd.Series(d, index=df.index))
    return out


def build(bars: dict) -> pd.DataFrame:
    q = bar_features(bars["QQQ"])[["ret_open", "vwap_gap", "r6"]].rename(
        columns={"ret_open": "q_ret_open", "vwap_gap": "q_vwap_gap", "r6": "q_r6"})
    frames = []
    for sym, df in bars.items():
        if sym in EXCLUDE or len(df) < 500:
            continue
        f = bar_features(df).join(q, how="left")
        f["sym"] = sym
        frames.append(f)
    data = pd.concat(frames)
    t = data.index.time
    data = data[(t >= pd.Timestamp("09:45").time()) & (t <= pd.Timestamp("14:00").time())]
    return data.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- models
class Linear(nn.Module):
    def __init__(self, k): super().__init__(); self.f = nn.Linear(k, 1)
    def forward(self, x): return self.f(x).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(self, x): return self.f(x).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.rnn = nn.LSTM(k, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(h[:, -1]).squeeze(-1)


def auc(y, s):
    order = np.argsort(s)
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def train(model, Xtr, ytr, Xdv, ydv, epochs=8, lr=1e-3, bs=2048, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_w = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-6))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
        s = predict(model, Xdv)
        a = auc(ydv, s)
        if a > best:
            best, best_state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.tensor(X[i:i + bs]))).numpy() for i in range(0, len(X), bs)])


def trade_stats(fwd_net):
    n = len(fwd_net)
    if n == 0:
        return {"n": 0, "mean": None, "win": None, "t": None}
    m, s = float(np.mean(fwd_net)), float(np.std(fwd_net, ddof=1)) if n > 1 else float("nan")
    return {"n": int(n), "mean": m, "win": float(np.mean(fwd_net > 0)), "t": m / s * np.sqrt(n) if n > 1 and s > 0 else None}


def pick_threshold(scores_dv, fwd_dv, min_n=30):
    """choose the score quantile on DEV that maximizes mean net return per trade (>= min_n trades)"""
    best = (None, -np.inf)
    for q in (0.90, 0.95, 0.98, 0.99, 0.995, 0.998):
        th = np.quantile(scores_dv, q)
        sel = fwd_dv[scores_dv >= th] - COST_RT
        if len(sel) >= min_n and sel.mean() > best[1]:
            best = (float(th), float(sel.mean()))
    return best[0]


def main():
    src = sys.argv[1]
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent)
    t0 = time.time()
    bars = pd.read_pickle(src)
    data = build(bars)
    days = np.array(sorted(data.date.unique()))
    tr_days, dv_days, te_days = days[:36], days[36:48], days[48:]
    split = np.where(data.date.isin(tr_days), "train", np.where(data.date.isin(dv_days), "dev", "test"))
    data["split"] = split
    data = data.dropna(subset=ALL_FEATS + ["fwd"])
    data["y"] = (data.fwd > COST_RT).astype(np.float32)
    print(f"rows {len(data):,}  symbols {data.sym.nunique()}  days {len(days)} "
          f"(train {tr_days[0].date()}~{tr_days[-1].date()}, dev ~{dv_days[-1].date()}, test ~{te_days[-1].date()})")
    print("label base rate (fwd > 0.2%):", {s: round(float(data[data.split == s].y.mean()), 4) for s in ("train", "dev", "test")})

    # standardize with TRAIN statistics only, clip outliers
    mu = data.loc[data.split == "train", ALL_FEATS].mean()
    sd = data.loc[data.split == "train", ALL_FEATS].std().replace(0, 1)
    Z = ((data[ALL_FEATS] - mu) / sd).clip(-6, 6).astype(np.float32)

    def xy(feats, s):
        m = (data.split == s).values
        return Z.loc[m, feats].values, data.y.values[m], data.fwd.values[m]

    results = {"meta": {"rows": int(len(data)), "symbols": int(data.sym.nunique()), "days": len(days),
                        "train": [str(tr_days[0].date()), str(tr_days[-1].date())],
                        "dev": [str(dv_days[0].date()), str(dv_days[-1].date())],
                        "test": [str(te_days[0].date()), str(te_days[-1].date())],
                        "cost_round_trip": COST_RT, "hold_minutes": HOLD * 5}}

    # ---------------- baselines on TEST
    te = data.split == "test"
    results["baseline_all_bars"] = trade_stats(data.fwd[te].values - COST_RT)
    results["baseline_v1_rule"] = trade_stats(data.fwd[te & (data.v1_signal == 1)].values - COST_RT)

    # ---------------- tabular models (3 seeds) -----------------
    def run_tab(name, cls, feats, seeds=(0, 1, 2), epochs=8):
        Xtr, ytr, _ = xy(feats, "train"); Xdv, ydv, fdv = xy(feats, "dev"); Xte, yte, fte = xy(feats, "test")
        dev_aucs, test_aucs, picks = [], [], []
        for sd_ in seeds:
            m, a = train(cls(len(feats)), Xtr, ytr, Xdv, ydv, epochs=epochs, seed=sd_)
            sdv, ste = predict(m, Xdv), predict(m, Xte)
            th = pick_threshold(sdv, fdv)
            dev_aucs.append(a); test_aucs.append(auc(yte, ste))
            picks.append(fte[ste >= th] - COST_RT if th is not None else np.array([]))
        sel = np.concatenate(picks)
        r = {"dev_auc": float(np.mean(dev_aucs)), "test_auc": float(np.mean(test_aucs)),
             "test_auc_seeds": [round(x, 4) for x in test_aucs], "test_trades": trade_stats(sel)}
        print(f"  {name:28s} devAUC {r['dev_auc']:.3f}  testAUC {r['test_auc']:.3f}  "
              f"test trades n={r['test_trades']['n']} mean {100*(r['test_trades']['mean'] or 0):+.3f}%")
        return r

    print("\n[models, all features]")
    results["logistic"] = run_tab("logistic (linear)", Linear, ALL_FEATS)
    results["mlp"] = run_tab("MLP 2x64", MLP, ALL_FEATS)

    print("\n[ablation, MLP]")
    results["ablation"] = {}
    feats = []
    for gname in ("price", "volume", "market", "time"):
        feats = feats + GROUPS[gname]
        results["ablation"]["+".join(list(GROUPS)[:list(GROUPS).index(gname) + 1])] = run_tab(f"MLP {gname} (cumulative)", MLP, feats, seeds=(0,))

    # ---------------- LSTM over last SEQ bars --------------------
    print("\n[LSTM]")
    data_sorted = data.reset_index().rename(columns={"Datetime": "ts", "index": "ts"})
    zs = Z.reset_index(drop=True)
    seq_idx, keep = [], []
    for _, g in data_sorted.groupby(["sym", "date"]).indices.items():
        g = np.sort(g)
        for j in range(SEQ - 1, len(g)):
            seq_idx.append(g[j - SEQ + 1: j + 1]); keep.append(g[j])
    seq_idx, keep = np.array(seq_idx), np.array(keep)
    Xs = zs.values[seq_idx]                       # (N, SEQ, F)
    sp = data_sorted.split.values[keep]; ys = data_sorted.y.values[keep]; fs = data_sorted.fwd.values[keep]
    m_tr, m_dv, m_te = sp == "train", sp == "dev", sp == "test"
    dv_a, te_a, picks = [], [], []
    for sd_ in (0, 1, 2):
        m, a = train(LSTMNet(Xs.shape[2]), Xs[m_tr], ys[m_tr], Xs[m_dv], ys[m_dv], epochs=6, seed=sd_)
        sdv, ste = predict(m, Xs[m_dv]), predict(m, Xs[m_te])
        th = pick_threshold(sdv, fs[m_dv])
        dv_a.append(a); te_a.append(auc(ys[m_te], ste))
        picks.append(fs[m_te][ste >= th] - COST_RT if th is not None else np.array([]))
    sel = np.concatenate(picks)
    results["lstm"] = {"dev_auc": float(np.mean(dv_a)), "test_auc": float(np.mean(te_a)),
                       "test_auc_seeds": [round(x, 4) for x in te_a], "test_trades": trade_stats(sel)}
    print(f"  {'LSTM(32), 12-bar window':28s} devAUC {results['lstm']['dev_auc']:.3f}  testAUC {results['lstm']['test_auc']:.3f}  "
          f"test trades n={results['lstm']['test_trades']['n']} mean {100*(results['lstm']['test_trades']['mean'] or 0):+.3f}%")

    b1, b2 = results["baseline_all_bars"], results["baseline_v1_rule"]
    print(f"\n[baselines on test, 30-min hold, net of 0.2%]  all bars n={b1['n']:,} mean {100*b1['mean']:+.3f}%  |  "
          f"v1 rule n={b2['n']} mean {100*(b2['mean'] or 0):+.3f}%")
    results["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    (out_dir / "nn_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"\nsaved {out_dir / 'nn_results.json'}  ({results['meta']['runtime_sec']} s)")


if __name__ == "__main__":
    main()
