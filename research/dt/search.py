import json, random, sys, time
from datetime import time as dtime
import sim

days = sorted(sim.matrices(12)[1].keys())
n = len(days)
FOLDS = [(str(days[0]), str(days[n // 3 - 1])), (str(days[n // 3]), str(days[2 * n // 3 - 1])), (str(days[2 * n // 3]), str(days[-1]))]

SPACE = dict(
    rolling_bars=[6, 12, 24],
    vol_mult=[1.0, 1.5, 2.0, 3.0],
    min_intraday_ret=[0.0, 0.01, 0.02, 0.03, 0.05],
    max_vwap_ext=[0.01, 0.02, 0.03, 0.05],
    max_atr_pct=[0.01, 0.02, 0.04],
    max_chase=[0.005, 0.01, 0.02],
    atr_stop_mult=[1.0, 1.5, 2.0, 3.0],
    max_stop_pct=[0.015, 0.025, 0.035, 0.05],
    use_vwap_stop=[True, False],
    rr_target=[1.0, 1.5, 2.0, 3.0],
    min_target_pct=[0.01, 0.02, 0.04, 0.06],
    trail_activate=[0.01, 0.02, 0.03, 0.05],
    trail_pullback=[0.007, 0.01, 0.015, 0.025],
    trail_use_vwap=[True, False],
    allow_bear_exceptions=[True, False],
    use_market_filter=[True, False],
    max_positions=[1, 2, 3],
    max_trades_per_day=[2, 3, 5],
    first_entry=[dtime(9, 35), dtime(9, 45), dtime(10, 0), dtime(10, 30)],
    no_new_entry=[dtime(11, 0), dtime(12, 0), dtime(14, 0)],
    force_close=[dtime(12, 0), dtime(14, 50), dtime(15, 50)],
    rank=["dv_ret", "vol_ratio", "low_ext"],
    min_dollar_vol=[2e6, 1e7, 5e7],
)


def enc(p):
    return {k: (v.strftime("%H:%M") if isinstance(v, dtime) else v) for k, v in p.items()}


def evaluate(p):
    return dict(params=enc(p), full=sim.run(p), folds=[sim.run(p, s, e) for s, e in FOLDS])


if __name__ == "__main__":
    N = int(sys.argv[1]); seed = int(sys.argv[2]); out = sys.argv[3]
    for rb in SPACE["rolling_bars"]:
        sim.matrices(rb)
    rnd = random.Random(seed)
    with open(out, "a", encoding="utf-8") as f:
        if seed == 0:
            f.write(json.dumps(evaluate({}), default=float) + "\n")
        for i in range(N):
            p = {k: rnd.choice(v) for k, v in SPACE.items()}
            if p["force_close"] <= p["no_new_entry"]:
                p["force_close"] = dtime(14, 50) if p["no_new_entry"] < dtime(14, 50) else dtime(15, 50)
            f.write(json.dumps(evaluate(p), default=float) + "\n")
            if i % 500 == 0:
                print(i, flush=True); f.flush()
