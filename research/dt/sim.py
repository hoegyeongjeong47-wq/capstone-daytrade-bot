"""
daytrade.py 로직 재현 5분봉 백테스터 (오프라인, 주문 없음)

체결 가정 (보수적):
- 신호: 5분봉 k 완성 시점에 판단 (실봇의 iloc[-2]와 동일)
- 진입: 봉 k+1 시가 * (1+slip). 시가가 VWAP 이하이거나 신호가 대비 +MAX_CHASE 초과면 취소 (실봇 실시간 검증 재현)
- 청산: 봉 고가/저가로 장중 터치 판정. 같은 봉에서 손절·익절 둘 다 닿으면 손절 우선.
  손절은 min(손절가, 시가)에 체결 (갭 하락 반영)
"""
import os
import math
from datetime import time as dtime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

BASE = dict(
    penny_max=5.0, surge_ret=0.10, allow_bear_exceptions=True, use_market_filter=True,
    max_positions=2, max_trades_per_day=5, daily_loss_limit=-0.03, min_order=5.0,
    commission=0.001, slip=0.0005,
    min_price=1.0, min_dollar_vol=2_000_000, max_atr_pct=0.04, max_vwap_ext=0.05, max_chase=0.02,
    min_intraday_ret=0.02, rolling_bars=12, vol_mult=1.5,
    atr_stop_mult=1.5, max_stop_pct=0.035, use_vwap_stop=True, rr_target=2.0, min_target_pct=0.04,
    trail_activate=0.02, trail_fee_buffer=0.003, trail_pullback=0.015, trail_use_vwap=True,
    first_entry=dtime(9, 35), no_new_entry=dtime(14, 0), force_close=dtime(14, 50),
    max_hold_bars=0, rank="dv_ret", min_bar_index=0, budget_ratio=0.98,
    # 몬테카를로용: 종목 마스크(bool 배열), 신호 누락 확률, 난수 시드
    sym_mask=None, miss_prob=0.0, seed=0,
)

_BARS = None
_IND = {}
_MAT = {}


def bars():
    global _BARS
    if _BARS is None:
        _BARS = pd.read_pickle(os.path.join(HERE, "bars5m.pkl"))
    return _BARS


def indicators(rolling_bars):
    """심볼별 -> {date: DataFrame(당일 정규장 + 지표)} (daytrade._compute_intraday_indicators 재현)"""
    if rolling_bars in _IND:
        return _IND[rolling_bars]
    res = {}
    for sym, df in bars().items():
        df = df.copy()
        pc = df["Close"].shift(1)
        tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
        df["ATR"] = tr.rolling(14).mean()
        df = df[(df.index.time >= dtime(9, 30)) & (df.index.time < dtime(16, 0))]
        per = {}
        for d, g in df.groupby(df.index.date):
            g = g.copy()
            g["ROLL_HIGH"] = g["High"].shift(1).rolling(rolling_bars, min_periods=3).max()
            g["ROLL_VOL"] = g["Volume"].shift(1).rolling(rolling_bars, min_periods=3).mean()
            tp = (g["High"] + g["Low"] + g["Close"]) / 3
            cv = g["Volume"].cumsum().replace(0, np.nan)
            g["VWAP"] = (tp * g["Volume"]).cumsum() / cv
            g["DV"] = (g["Close"] * g["Volume"]).cumsum()
            g["OPEN0"] = g["Open"].iloc[0]
            per[d] = g
        res[sym] = per
    _IND[rolling_bars] = res
    return res


def matrices(rolling_bars):
    """일자별 [종목 x 봉] 행렬 (QQQ 시각 기준 정렬, 결측 NaN)"""
    if rolling_bars in _MAT:
        return _MAT[rolling_bars]
    ind = indicators(rolling_bars)
    syms = [s for s in ind if s != "QQQ"]
    cols = ["Open", "High", "Low", "Close", "Volume", "ATR", "ROLL_HIGH", "ROLL_VOL", "VWAP", "DV", "OPEN0"]
    out = {}
    for d, qd in ind["QQQ"].items():
        idx = qd.index
        M = {c: np.full((len(syms), len(idx)), np.nan) for c in cols}
        have = np.zeros((len(syms), len(idx)), bool)
        for k, s in enumerate(syms):
            g = ind[s].get(d)
            if g is None:
                continue
            g = g.reindex(idx)
            for c in cols:
                M[c][k] = g[c].to_numpy(dtype=float)
            have[k] = g["Close"].notna().to_numpy()
        M["NBAR"] = np.where(have, np.cumsum(have, axis=1) - 1, -1)
        out[d] = dict(times=[t.time() for t in idx], q_close=qd["Close"].to_numpy(float),
                      q_vwap=qd["VWAP"].to_numpy(float), M=M)
    _MAT[rolling_bars] = (syms, out)
    return _MAT[rolling_bars]


def stop_target(p, entry, vwap, atr):
    atr_stop = entry - p["atr_stop_mult"] * atr
    max_loss = entry * (1 - p["max_stop_pct"])
    stop = max(vwap if p["use_vwap_stop"] else 0, atr_stop, max_loss)
    if entry - stop < entry * 0.005:
        stop = max(atr_stop, max_loss)
    if stop >= entry:
        stop = max_loss
    tgt = max(entry + p["rr_target"] * (entry - stop), entry * (1 + p["min_target_pct"]))
    return stop, tgt


def run(params=None, start=None, end=None, record=False, initial=100.0):
    p = dict(BASE)
    if params:
        p.update(params)
    syms, mats = matrices(p["rolling_bars"])
    days = sorted(mats.keys())
    if start:
        days = [d for d in days if str(d) >= start]
    if end:
        days = [d for d in days if str(d) <= end]
    equity = initial
    eq_curve, trades = [], []
    C, SL = p["commission"], p["slip"]
    rank = p["rank"]
    rng = np.random.default_rng(p["seed"])
    mask = p["sym_mask"]

    for d in days:
        D = mats[d]
        M = D["M"]
        O, H, L, CL, V = M["Open"], M["High"], M["Low"], M["Close"], M["Volume"]
        ATR, RH, RV, VW, DV, O0, NB = M["ATR"], M["ROLL_HIGH"], M["ROLL_VOL"], M["VWAP"], M["DV"], M["OPEN0"], M["NBAR"]
        with np.errstate(invalid="ignore", divide="ignore"):
            iret = CL / O0 - 1
            ext = CL / VW - 1
            base = ((CL >= p["min_price"]) & (DV >= p["min_dollar_vol"]) & (O0 > 0) & (ATR > 0) & (VW > 0)
                    & (ATR / CL <= p["max_atr_pct"]) & (ext <= p["max_vwap_ext"])
                    & (CL > VW) & (iret >= p["min_intraday_ret"]) & (CL > RH) & (V >= RV * p["vol_mult"])
                    & (NB >= max(3, p["min_bar_index"])))
            if mask is not None:
                base &= mask[:, None]
            exc = (CL < p["penny_max"]) | (iret >= p["surge_ret"])
            if rank == "dv_ret":
                score = DV * np.maximum(0.01, iret)
            elif rank == "vol_ratio":
                score = V / RV
            else:
                score = -ext
        times = D["times"]
        bull_v = (D["q_close"] > D["q_vwap"]) if p["use_market_filter"] else np.ones(len(times), bool)
        cash = equity * p["budget_ratio"]
        reserve = equity - cash
        start_eq = cash
        positions = {}
        traded = set()
        n_trades = 0
        realized = 0.0
        pending = []

        for ti, t in enumerate(times):
            # 1) 직전 봉 신호 -> 이번 봉 시가 진입
            for c in pending:
                k = c["k"]
                if p["miss_prob"] > 0 and rng.random() < p["miss_prob"]:
                    continue  # 데이터 지연/API 실패 등으로 신호를 놓친 상황
                op = O[k, ti]
                if np.isnan(op) or len(positions) >= p["max_positions"] or n_trades >= p["max_trades_per_day"]:
                    continue
                if op <= c["vwap"] or op / c["price"] - 1 > p["max_chase"]:
                    continue
                fill = op * (1 + SL)
                used = sum(x["cost"] for x in positions.values())
                alloc = min(cash, (cash + used) / p["max_positions"])
                if alloc < p["min_order"]:
                    continue
                stop, tgt = stop_target(p, fill, c["vwap"], c["atr"])
                if fill - stop <= 0:
                    continue
                cash -= alloc
                positions[k] = dict(qty=alloc * (1 - C) / fill, entry=fill, cost=alloc, stop=stop, tgt=tgt, high=fill,
                                    trail=False, vwap=c["vwap"], t=t, bars=0, bear=c["bear"])
                traded.add(k)
                n_trades += 1
            pending = []

            # 2) 보유 포지션 청산
            force = t >= p["force_close"]
            for k in list(positions):
                o = O[k, ti]
                if np.isnan(o):
                    continue
                ps = positions[k]
                hi, lo, cl = H[k, ti], L[k, ti], CL[k, ti]
                ps["bars"] += 1
                if ps["trail"]:
                    eff = max(ps["stop"], ps["entry"] * (1 + p["trail_fee_buffer"]),
                              ps["vwap"] if p["trail_use_vwap"] else 0, ps["high"] * (1 - p["trail_pullback"]))
                else:
                    eff = ps["stop"]
                px = None
                if force:
                    px, why = o, "EOD"
                elif lo <= eff:
                    px, why = min(eff, o), ("TRAIL" if ps["trail"] else "STOP")
                elif hi >= ps["tgt"]:
                    px, why = max(ps["tgt"], o), "TP"
                elif p["max_hold_bars"] and ps["bars"] >= p["max_hold_bars"]:
                    px, why = cl, "TIME"
                if px is None:
                    ps["high"] = max(ps["high"], hi)
                    if not ps["trail"] and ps["high"] >= ps["entry"] * (1 + p["trail_activate"]):
                        ps["trail"] = True
                    ps["vwap"] = VW[k, ti]
                    continue
                proceeds = ps["qty"] * px * (1 - SL) * (1 - C)
                cash += proceeds
                pnl = proceeds - ps["cost"]
                realized += pnl
                trades.append(dict(date=str(d), sym=syms[k], entry_t=str(ps["t"]), exit_t=str(t),
                                   pnl=pnl, ret=pnl / ps["cost"], why=why, bear=ps["bear"]))
                del positions[k]

            # 3) 신규 신호
            if t < p["first_entry"] or t >= p["no_new_entry"] or force:
                continue
            if len(positions) >= p["max_positions"] or n_trades >= p["max_trades_per_day"]:
                continue
            unreal = 0.0
            for k, ps in positions.items():
                if not np.isnan(CL[k, ti]):
                    unreal += (CL[k, ti] - ps["entry"]) * ps["qty"]
            if (realized + unreal) / max(1.0, start_eq) <= p["daily_loss_limit"]:
                continue
            bull = bool(bull_v[ti])
            ok = base[:, ti].copy()
            if not bull:
                if not p["allow_bear_exceptions"]:
                    continue
                ok &= exc[:, ti]
            ks = [k for k in np.nonzero(ok)[0] if k not in positions and k not in traded]
            ks.sort(key=lambda k: score[k, ti], reverse=True)
            pending = [dict(k=k, price=CL[k, ti], vwap=VW[k, ti], atr=ATR[k, ti], bear=not bull)
                       for k in ks[: p["max_positions"] - len(positions)]]

        for k, ps in list(positions.items()):
            col = CL[k][~np.isnan(CL[k])]
            proceeds = ps["qty"] * col[-1] * (1 - SL) * (1 - C)
            cash += proceeds
            trades.append(dict(date=str(d), sym=syms[k], entry_t=str(ps["t"]), exit_t="close",
                               pnl=proceeds - ps["cost"], ret=(proceeds - ps["cost"]) / ps["cost"], why="EOD2", bear=ps["bear"]))
        equity = cash + reserve
        eq_curve.append(equity)
    return metrics(eq_curve, trades, initial, record)


def metrics(eq, trades, initial, record):
    if not eq:
        return {}
    peak, mdd = initial, 0.0
    for v in eq:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    r = np.diff([initial] + eq) / np.array([initial] + eq[:-1])
    sharpe = float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0
    gp = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gl = -sum(t["pnl"] for t in trades if t["pnl"] <= 0)
    out = dict(ret=round((eq[-1] / initial - 1) * 100, 2), mdd=round(mdd * 100, 2), sharpe=round(sharpe, 2),
               trades=len(trades), win=round(100 * sum(t["pnl"] > 0 for t in trades) / max(1, len(trades)), 1),
               pf=round(gp / gl, 2) if gl > 0 else 0.0,
               avg=round(100 * float(np.mean([t["ret"] for t in trades])), 3) if trades else 0.0)
    if record:
        out["equity"] = eq
        out["trade_list"] = trades
    return out


if __name__ == "__main__":
    import time, collections
    t0 = time.time()
    matrices(12)
    t1 = time.time()
    r = run(record=True)
    print({k: v for k, v in r.items() if k not in ("equity", "trade_list")}, f"prep {t1-t0:.1f}s run {time.time()-t1:.2f}s")
    c = collections.defaultdict(lambda: [0, 0.0])
    for t in r["trade_list"]:
        c[t["why"]][0] += 1
        c[t["why"]][1] += t["pnl"]
    print({k: (v[0], round(v[1], 2)) for k, v in c.items()})
    b = [t for t in r["trade_list"] if t["bear"]]
    print("bear-exception trades", len(b), round(sum(t["pnl"] for t in b), 2))
