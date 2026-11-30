"""mc_results*.jsonl 요약: python mc_summary.py"""
import glob
import json
import numpy as np

rows = []
for fn in glob.glob("mc_results*.jsonl"):
    with open(fn, encoding="utf-8") as f:
        rows += [json.loads(l) for l in f if l.strip()]
names = [k for k in rows[0] if isinstance(rows[0][k], dict)] if rows else []
print(f"시나리오 수: {len(rows)}")
print(f"{'전략':<15}{'구간수익 중앙':>10}{'수익>0 확률':>11}{'하위5%':>9}{'MDD중앙':>9}{'60일경로 중앙':>12}{'60일 하위5%':>11}{'평균거래':>8}")
for n in names:
    r = np.array([x[n]["ret"] for x in rows])
    m = np.array([x[n]["mdd"] for x in rows])
    b = np.array([x[n]["boot60_ret"] for x in rows])
    t = np.array([x[n]["trades"] for x in rows])
    print(f"{n:<15}{np.median(r):>+10.2f}{(r > 0).mean() * 100:>10.1f}%{np.percentile(r, 5):>+9.2f}{np.median(m):>9.2f}"
          f"{np.median(b):>+12.2f}{np.percentile(b, 5):>+11.2f}{t.mean():>8.1f}")
if "original" in names:
    for n in names:
        if n == "original":
            continue
        w = np.mean([x[n]["ret"] > x["original"]["ret"] for x in rows]) * 100
        print(f"{n} 가 같은 시나리오에서 original 보다 나은 비율: {w:.1f}%")
