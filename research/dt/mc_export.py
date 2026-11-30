"""mc_results*.jsonl -> export/ 요약 CSV (대시보드용)"""
import csv
import glob
import json
import os
from datetime import datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "export")
os.makedirs(OUT, exist_ok=True)
TOTAL = 90000
LABEL = {"original": "원본", "improved": "수정본 (적용됨)", "improved_v2.5": "수정본 (거래량 2.5배)"}

rows = []
for fn in glob.glob(os.path.join(HERE, "mc_results*.jsonl")):
    with open(fn, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # 쓰는 중인 마지막 줄
names = [k for k in LABEL if rows and k in rows[0]]
now = datetime.now().strftime("%Y-%m-%d %H:%M")

with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["strategy", "label", "scenarios", "median_ret", "p_profit", "p5_ret", "p95_ret", "median_mdd",
                "boot60_median", "boot60_p5", "avg_trades", "beat_original"])
    for n in names:
        r = np.array([x[n]["ret"] for x in rows])
        b = np.array([x[n]["boot60_ret"] for x in rows])
        beat = "" if n == "original" else round(float(np.mean([x[n]["ret"] > x["original"]["ret"] for x in rows])) * 100, 1)
        w.writerow([n, LABEL[n], len(rows), round(float(np.median(r)), 2), round(float((r > 0).mean()) * 100, 1),
                    round(float(np.percentile(r, 5)), 2), round(float(np.percentile(r, 95)), 2),
                    round(float(np.median([x[n]["mdd"] for x in rows])), 2),
                    round(float(np.median(b)), 2), round(float(np.percentile(b, 5)), 2),
                    round(float(np.mean([x[n]["trades"] for x in rows])), 1), beat])

edges = np.arange(-50, 12.5, 2.5)
with open(os.path.join(OUT, "hist.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["strategy", "label", "bin_lo", "bin_hi", "share"])
    for n in names:
        r = np.clip([x[n]["ret"] for x in rows], edges[0], edges[-1] - 1e-9)
        c, _ = np.histogram(r, bins=edges)
        for lo, hi, k in zip(edges[:-1], edges[1:], c):
            w.writerow([n, LABEL[n], float(lo), float(hi), round(100 * k / len(rows), 3)])

# 슬리피지 구간별 중앙 수익률
sl_edges = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.0031]
with open(os.path.join(OUT, "by_slippage.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["strategy", "label", "slip_pct", "median_ret", "scenarios"])
    for n in names:
        for lo, hi in zip(sl_edges[:-1], sl_edges[1:]):
            sel = [x[n]["ret"] for x in rows if lo <= x["slip"] < hi]
            if sel:
                w.writerow([n, LABEL[n], round((lo + hi) / 2 * 100, 3), round(float(np.median(sel)), 2), len(sel)])

with open(os.path.join(OUT, "progress.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["done", "total", "pct", "updated_at"])
    w.writerow([len(rows), TOTAL, round(100 * len(rows) / TOTAL, 1), now])
print(len(rows), "scenarios exported to", OUT)
