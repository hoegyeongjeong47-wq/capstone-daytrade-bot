"""
몬테카를로 무작위 상황 시뮬레이션 (계속 실행, Ctrl+C 또는 프로세스 종료로 중단)

시나리오마다 무작위로:
- 워치리스트: 전체 종목 중 50~90%만 사용 (다른 날 다른 랭킹 상황 가정)
- 슬리피지: 편도 0.02% ~ 0.30%
- 신호 누락: 0 ~ 30% (yfinance 지연, API 오류 등)
- 기간: 연속 15 ~ 60거래일 구간을 무작위 선택
- 일별 순서 섞기(블록 부트스트랩)로 60일 경로 재구성 -> 자산곡선/MDD 분포
같은 시나리오에서 모든 전략을 동시에 돌려 공정 비교 -> mc_results.jsonl 에 누적
"""
import json
import sys
import time
from datetime import time as T
import numpy as np
import sim

CONFIGS = {
    "original": {},
    "improved": {"vol_mult": 3.0, "no_new_entry": T(11, 0), "max_trades_per_day": 2},
    "improved_v2.5": {"vol_mult": 2.5, "no_new_entry": T(11, 0), "max_trades_per_day": 2},
}


def path_stats(daily_rets, rng, n_days=60, block=5):
    """일별 수익률 블록 부트스트랩으로 가상의 60일 경로 생성"""
    r = np.asarray(daily_rets)
    if len(r) == 0:
        return 0.0, 0.0
    out = []
    while len(out) < n_days:
        s = rng.integers(0, max(1, len(r) - block + 1))
        out.extend(r[s:s + block])
    eq = np.cumprod(1 + np.array(out[:n_days]))
    mdd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min())
    return float(eq[-1] - 1), mdd


def scenario(seed, syms, days):
    rng = np.random.default_rng(seed)
    frac = rng.uniform(0.5, 0.9)
    mask = rng.random(len(syms)) < frac
    slip = rng.uniform(0.0002, 0.003)
    miss = rng.uniform(0.0, 0.3)
    L = int(rng.integers(15, len(days) + 1))
    s = int(rng.integers(0, len(days) - L + 1))
    start, end = str(days[s]), str(days[s + L - 1])
    res = dict(seed=seed, frac=round(frac, 3), slip=round(slip, 5), miss=round(miss, 3), start=start, end=end, days=L)
    for name, cfg in CONFIGS.items():
        p = dict(cfg, sym_mask=mask, slip=slip, miss_prob=miss, seed=seed)
        r = sim.run(p, start, end, record=True)
        eq = [100.0] + r["equity"]
        dr = np.diff(eq) / np.array(eq[:-1])
        bret, bmdd = path_stats(dr, rng)
        res[name] = dict(ret=float(r["ret"]), mdd=float(r["mdd"]), trades=r["trades"], win=float(r["win"]),
                         boot60_ret=round(bret * 100, 2), boot60_mdd=round(bmdd * 100, 2))
    return res


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "mc_results.jsonl"
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else int(time.time())
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # 0 = 무한
    syms, mats = sim.matrices(12)
    days = sorted(mats.keys())
    i = 0
    with open(out, "a", encoding="utf-8") as f:
        while limit == 0 or i < limit:
            f.write(json.dumps(scenario(seed0 + i, syms, days)) + "\n")
            f.flush()
            i += 1
            if i % 200 == 0:
                print(i, "scenarios", flush=True)
