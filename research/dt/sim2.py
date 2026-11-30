"""
범용 5분봉 단타 엔진 (롱 전용). 전략 함수가 진입 후보를 만들고, 엔진이 체결/청산/자금을 처리.

전략 함수: sig(F, p) -> dict(ok=[S,T] bool, score=[S,T], stop=[S,T] 가격, target=[S,T] 가격 또는 NaN)
  - 봉 t 완성 시점 판단, 봉 t+1 시가 진입 (+슬리피지)
  - 손절/익절은 봉 고가·저가 터치, 같은 봉 동시 터치 시 손절 우선, 갭은 시가 체결
  - exit_time 도달 시 시가 청산, 장 마감 전 강제 청산
F: 일자별 피처 (features() 참고)
"""
import math
from datetime import time as dtime
import numpy as np
import sim as base_sim

ENGINE = dict(
    max_positions=2, max_trades_per_day=3, daily_loss_limit=-0.03, budget_ratio=0.98, min_order=5.0,
    commission=0.001, slip=0.0005, first_entry=dtime(9, 40), no_new_entry=dtime(15, 0),
    exit_time=dtime(15, 50), trail_activate=0.0, trail_pullback=0.0, max_hold_bars=0,
    sym_mask=None, miss_prob=0.0, seed=0,
)

_F = None


def features():
    """일자별: 기본 행렬 + 전일 종가, 시가 범위(OR), QQQ 당일 수익률 등"""
    global _F
    if _F is not None:
        return _F
    syms, mats = base_sim.matrices(12)
    days = sorted(mats)
    S = len(syms)
    prev_close = np.full(S, np.nan)
    q_prev = np.nan
    prev_dv = np.full(S, np.nan)   # 전일 거래대금
    F = {}
    for d in days:
        D = mats[d]
        M = D["M"]
        CL, O, H, L, V = M["Close"], M["Open"], M["High"], M["Low"], M["Volume"]
        T = CL.shape[1]
        with np.errstate(all="ignore"):
            hi_so_far = np.fmax.accumulate(np.where(np.isnan(H), -np.inf, H), axis=1)
            lo_so_far = np.fmin.accumulate(np.where(np.isnan(L), np.inf, L), axis=1)
            cumv = np.nancumsum(V, axis=1)
            day_dv = np.nansum(CL * V, axis=1)
            or_hi = {n: np.nanmax(H[:, :n], axis=1) for n in (1, 3, 6)}
            or_lo = {n: np.nanmin(L[:, :n], axis=1) for n in (1, 3, 6)}
        qc = D["q_close"]
        F[d] = dict(times=D["times"], O=O, H=H, L=L, C=CL, V=V, VW=M["VWAP"], ATR=M["ATR"], O0=M["OPEN0"],
                    DV=M["DV"], RH=M["ROLL_HIGH"], RV=M["ROLL_VOL"], HI=hi_so_far, LO=lo_so_far, CUMV=cumv,
                    PC=prev_close.copy(), PDV=prev_dv.copy(), ORH=or_hi, ORL=or_lo,
                    QC=qc, QVW=D["q_vwap"], QO=qc[0] if len(qc) else np.nan, QPC=q_prev)
        last = np.array([row[~np.isnan(row)][-1] if (~np.isnan(row)).any() else np.nan for row in CL])
        prev_close = np.where(np.isnan(last), prev_close, last)
        prev_dv = np.where(day_dv > 0, day_dv, prev_dv)
        q_prev = qc[-1] if len(qc) else q_prev
    _F = (syms, days, F)
    return _F


def run(sig, params=None, start=None, end=None, record=False, initial=100.0):
    p = dict(ENGINE)
    if params:
        p.update(params)
    syms, days, F = features()
    if start:
        days = [d for d in days if str(d) >= start]
    if end:
        days = [d for d in days if str(d) <= end]
    rng = np.random.default_rng(p["seed"])
    C, SL = p["commission"], p["slip"]
    equity = initial
    eq, trades = [], []
    for d in days:
        f = F[d]
        s = sig(f, p)
        ok, score, STOP, TGT = s["ok"], s["score"], s["stop"], s["target"]
        if p["sym_mask"] is not None:
            ok = ok & p["sym_mask"][:, None]
        O, H, L, CL = f["O"], f["H"], f["L"], f["C"]
        times = f["times"]
        cash = equity * p["budget_ratio"]
        reserve = equity - cash
        start_eq = cash
        pos, traded, pending = {}, set(), []
        n_tr, realized = 0, 0.0
        for ti, t in enumerate(times):
            for k, sp, tp in pending:
                if len(pos) >= p["max_positions"] or n_tr >= p["max_trades_per_day"]:
                    break
                if p["miss_prob"] and rng.random() < p["miss_prob"]:
                    continue
                op = O[k, ti]
                if np.isnan(op) or op <= sp:
                    continue
                fill = op * (1 + SL)
                used = sum(x["cost"] for x in pos.values())
                alloc = min(cash, (cash + used) / p["max_positions"])
                if alloc < p["min_order"]:
                    continue
                cash -= alloc
                pos[k] = dict(qty=alloc * (1 - C) / fill, entry=fill, cost=alloc, stop=sp, tgt=tp, high=fill, bars=0, t=t)
                traded.add(k)
                n_tr += 1
            pending = []
            force = t >= p["exit_time"]
            for k in list(pos):
                o = O[k, ti]
                if np.isnan(o):
                    continue
                ps = pos[k]
                ps["bars"] += 1
                stop = ps["stop"]
                if p["trail_activate"] and ps["high"] >= ps["entry"] * (1 + p["trail_activate"]):
                    stop = max(stop, ps["high"] * (1 - p["trail_pullback"]), ps["entry"] * 1.003)
                px = None
                if force:
                    px, why = o, "EOD"
                elif L[k, ti] <= stop:
                    px, why = min(stop, o), "STOP"
                elif not np.isnan(ps["tgt"]) and H[k, ti] >= ps["tgt"]:
                    px, why = max(ps["tgt"], o), "TP"
                elif p["max_hold_bars"] and ps["bars"] >= p["max_hold_bars"]:
                    px, why = CL[k, ti], "TIME"
                if px is None:
                    ps["high"] = max(ps["high"], H[k, ti])
                    continue
                proceeds = ps["qty"] * px * (1 - SL) * (1 - C)
                cash += proceeds
                pnl = proceeds - ps["cost"]
                realized += pnl
                trades.append(dict(date=str(d), sym=syms[k], t_in=str(ps["t"]), t_out=str(t), pnl=pnl, ret=pnl / ps["cost"], why=why))
                del pos[k]
            if t < p["first_entry"] or t >= p["no_new_entry"] or force:
                continue
            if len(pos) >= p["max_positions"] or n_tr >= p["max_trades_per_day"]:
                continue
            unreal = sum((CL[k, ti] - ps["entry"]) * ps["qty"] for k, ps in pos.items() if not np.isnan(CL[k, ti]))
            if (realized + unreal) / max(1.0, start_eq) <= p["daily_loss_limit"]:
                continue
            col = ok[:, ti]
            if not col.any():
                continue
            ks = [k for k in np.nonzero(col)[0] if k not in pos and k not in traded]
            ks.sort(key=lambda k: score[k, ti], reverse=True)
            pending = [(k, STOP[k, ti], TGT[k, ti]) for k in ks[: p["max_positions"] - len(pos)]]
        for k, ps in list(pos.items()):
            c = CL[k][~np.isnan(CL[k])][-1]
            proceeds = ps["qty"] * c * (1 - SL) * (1 - C)
            cash += proceeds
            trades.append(dict(date=str(d), sym=syms[k], t_in=str(ps["t"]), t_out="close", pnl=proceeds - ps["cost"], ret=(proceeds - ps["cost"]) / ps["cost"], why="EOD2"))
        equity = cash + reserve
        eq.append(equity)
    return base_sim.metrics(eq, trades, initial, record)


def split():
    _, days, _ = features()
    n = len(days)
    design = [str(x) for x in days[: n - 20]]
    hold = [str(x) for x in days[n - 20:]]
    return design, hold
