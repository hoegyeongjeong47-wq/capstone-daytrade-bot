"""
새 진입 로직 후보 (롱 전용). 각 함수는 sim2 엔진용 sig(F, p).
공통 유동성 필터: 전일 거래대금 >= p['min_pdv'], 가격 >= p['min_px']
"""
import numpy as np

NAN = np.nan


def _liq(F, p):
    C = F["C"]
    return (F["PDV"][:, None] >= p.get("min_pdv", 2e8)) & (C >= p.get("min_px", 5.0))


def _bar_idx(F):
    T = F["C"].shape[1]
    return np.broadcast_to(np.arange(T), F["C"].shape)


def _rvol(F):
    """당일 누적 거래대금 / (전일 거래대금 * 경과 비율). 장 초반 거래 집중을 감안해 비율에 0.6승."""
    T = F["C"].shape[1]
    frac = ((np.arange(T) + 1) / 78.0) ** 0.6
    with np.errstate(all="ignore"):
        return F["DV"] / (F["PDV"][:, None] * frac[None, :])


def _out(ok, score, stop, target):
    ok = ok & np.isfinite(stop) & np.isfinite(score)
    return dict(ok=ok, score=np.where(ok, score, -np.inf), stop=stop, target=target)


# A. 시가 범위 돌파 (ORB)
def orb(F, p):
    n = p.get("or_bars", 3)
    C, ATR = F["C"], F["ATR"]
    orh, orl = F["ORH"][n][:, None], F["ORL"][n][:, None]
    t = _bar_idx(F)
    rv = _rvol(F)
    with np.errstate(all="ignore"):
        rng_pct = (orh - orl) / C
        ok = (_liq(F, p) & (t >= n) & (t <= n + p.get("window", 12)) & (C > orh) & (C > F["VW"])
              & (rv >= p.get("rvol", 1.5)) & (rng_pct <= p.get("max_or_pct", 0.04)))
        if p.get("qqq_up", True):
            ok &= (F["QC"] > F["QVW"])[None, :]
        stop = np.where(p.get("stop_mode", "or") == "or", np.broadcast_to(orl, C.shape), C - p.get("stop_atr", 2.0) * ATR)
        stop = np.maximum(stop, C * (1 - p.get("max_stop", 0.04)))
        R = C - stop
        tgt = C + p.get("rr", 0) * R if p.get("rr", 0) else np.full(C.shape, NAN)
    return _out(ok, rv, stop, tgt)


# B. 갭업 추세 지속: 갭업 + 시가 위 유지 + VWAP 눌림 후 재돌파
def gap_go(F, p):
    C, VW, ATR = F["C"], F["VW"], F["ATR"]
    t = _bar_idx(F)
    with np.errstate(all="ignore"):
        gap = F["O0"][:, :1] / F["PC"][:, None] - 1
        prevC = np.concatenate([np.full((C.shape[0], 1), NAN), C[:, :-1]], axis=1)
        prevL = np.concatenate([np.full((C.shape[0], 1), NAN), F["L"][:, :-1]], axis=1)
        touched = prevL <= VW * (1 + p.get("touch", 0.002))
        ok = (_liq(F, p) & (t >= 3) & (gap >= p.get("gap", 0.02)) & (gap <= p.get("max_gap", 0.15))
              & touched & (C > VW) & (C > prevC) & (C >= F["O0"][:, :1]))
        if p.get("qqq_up", True):
            ok &= (F["QC"] > F["QVW"])[None, :]
        stop = np.maximum(np.minimum(F["L"], VW) - p.get("stop_atr", 0.5) * ATR, C * (1 - p.get("max_stop", 0.04)))
        R = C - stop
        tgt = C + p.get("rr", 0) * R if p.get("rr", 0) else np.full(C.shape, NAN)
    return _out(ok, gap, stop, tgt)


# C. VWAP 평균회귀: 장중 과매도 후 반등 봉에서 매수, 목표 VWAP
def vwap_revert(F, p):
    C, VW, ATR, O = F["C"], F["VW"], F["ATR"], F["O"]
    t = _bar_idx(F)
    with np.errstate(all="ignore"):
        dev = (C - VW) / ATR
        prevC = np.concatenate([np.full((C.shape[0], 1), NAN), C[:, :-1]], axis=1)
        dd = C / F["O0"][:, :1] - 1
        ok = (_liq(F, p) & (t >= 6) & (dev <= -p.get("dev_atr", 3.0)) & (dd <= -p.get("min_drop", 0.02))
              & (C > O) & (C > prevC))
        if p.get("qqq_ok", True):
            ok &= (F["QC"] > F["QVW"] * (1 - 0.003))[None, :]
        stop = C - p.get("stop_atr", 1.5) * ATR
        tgt = C + p.get("tgt_frac", 1.0) * (VW - C)
    return _out(ok, -dev, stop, tgt)


# D. 갭다운 반전: 갭다운 후 시가 범위 상단 회복 시 매수, 목표 전일 종가
def gap_fade(F, p):
    n = p.get("or_bars", 3)
    C = F["C"]
    t = _bar_idx(F)
    with np.errstate(all="ignore"):
        gap = F["O0"][:, :1] / F["PC"][:, None] - 1
        orh, orl = F["ORH"][n][:, None], F["ORL"][n][:, None]
        ok = (_liq(F, p) & (t >= n) & (t <= n + p.get("window", 12)) & (gap <= -p.get("gap", 0.02))
              & (gap >= -0.15) & (C > orh) & (C > F["VW"]))
        stop = np.maximum(np.broadcast_to(orl, C.shape), C * (1 - p.get("max_stop", 0.04)))
        tgt = C + p.get("tgt_frac", 1.0) * (F["PC"][:, None] - C)
        tgt = np.where(tgt > C * 1.003, tgt, NAN)
    return _out(ok & np.isfinite(tgt), -gap, stop, tgt)


# E. 상대강도 보유: 정해진 시각에 QQQ 대비 가장 강한 종목을 사서 장 마감까지
def rel_strength(F, p):
    C, VW, ATR = F["C"], F["VW"], F["ATR"]
    t = _bar_idx(F)
    k = p.get("at_bar", 6)
    with np.errstate(all="ignore"):
        q_ret = F["QC"] / F["QO"] - 1
        ret = C / F["O0"][:, :1] - 1
        rs = ret - q_ret[None, :]
        ok = (_liq(F, p) & (t == k) & (rs >= p.get("min_rs", 0.02)) & (C > VW) & (C >= F["HI"] * (1 - p.get("near_high", 0.01)))
              & (ret <= p.get("max_ret", 0.12)))
        if p.get("qqq_up", True):
            ok &= (q_ret > 0)[None, :]
        stop = np.maximum(C - p.get("stop_atr", 3.0) * ATR, C * (1 - p.get("max_stop", 0.05)))
        tgt = np.full(C.shape, NAN)
    return _out(ok, rs, stop, tgt)


FAMILIES = {"orb": orb, "gap_go": gap_go, "vwap_revert": vwap_revert, "gap_fade": gap_fade, "rel_strength": rel_strength}

GRIDS = {
    "orb": dict(or_bars=[1, 3, 6], rvol=[1.0, 1.5, 2.5], window=[6, 24], stop_mode=["or", "atr"], rr=[0, 2.0], qqq_up=[True, False], max_or_pct=[0.03, 0.06]),
    "gap_go": dict(gap=[0.01, 0.02, 0.04], stop_atr=[0.3, 1.0], rr=[0, 1.5, 3.0], qqq_up=[True, False], touch=[0.0, 0.004]),
    "vwap_revert": dict(dev_atr=[2.0, 3.0, 4.0], min_drop=[0.01, 0.02, 0.04], stop_atr=[1.0, 2.0, 3.0], tgt_frac=[0.5, 1.0], qqq_ok=[True, False]),
    "gap_fade": dict(gap=[0.01, 0.02, 0.04], or_bars=[1, 3, 6], window=[6, 24], tgt_frac=[0.5, 1.0], max_stop=[0.03, 0.06]),
    "rel_strength": dict(at_bar=[3, 6, 12, 24], min_rs=[0.01, 0.02, 0.04], stop_atr=[2.0, 4.0], near_high=[0.005, 0.02], qqq_up=[True, False]),
}
ENGINE_GRID = dict(max_positions=[1, 2], exit_time=["15:50", "12:00"])
