"""설계 구간(앞 40일)만 사용해 전략 계열별 그리드 평가. 검증 구간(마지막 20일)은 절대 사용하지 않음."""
import itertools
import json
import sys
import time
from datetime import time as dtime
import sim2
import strategies as S

design, hold = sim2.split()
D1 = (design[0], design[len(design) // 2 - 1])
D2 = (design[len(design) // 2], design[-1])


def grid(d):
    keys = list(d)
    for vals in itertools.product(*[d[k] for k in keys]):
        yield dict(zip(keys, vals))


def to_engine(e):
    h, m = map(int, e["exit_time"].split(":"))
    return dict(max_positions=e["max_positions"], exit_time=dtime(h, m), no_new_entry=min(dtime(15, 0), dtime(h, m)))


if __name__ == "__main__":
    fams = sys.argv[1:] or list(S.FAMILIES)
    out = open("explore_results.jsonl", "a", encoding="utf-8")
    for fam in fams:
        fn = S.FAMILIES[fam]
        t0 = time.time()
        n = 0
        for sp in grid(S.GRIDS[fam]):
            for ep in grid(S.ENGINE_GRID):
                p = dict(sp, **to_engine(ep))
                r1 = sim2.run(fn, p, *D1)
                r2 = sim2.run(fn, p, *D2)
                out.write(json.dumps(dict(fam=fam, sp=sp, ep=ep, d1=r1, d2=r2), default=float) + "\n")
                n += 1
        out.flush()
        print(fam, n, f"{time.time() - t0:.0f}s", flush=True)
    print("design", D1, D2, "holdout(unused)", hold[0], hold[-1])
