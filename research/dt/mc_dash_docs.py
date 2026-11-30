"""export/*.csv -> 대시보드 저장소 문서(JSON 파일)로 변환. 인자: 출력 폴더"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "export")
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
KEY = {"original": "original", "improved": "improved", "improved_v2.5": "improved_v25"}
writes = []


def doc(collection, doc_id, data):
    fn = os.path.join(OUT, f"{collection.replace('/', '_')}__{doc_id}.json")
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    writes.append({"op": "set", "collection": collection, "doc_id": doc_id, "file_path": fn})


def num(v):
    return None if v == "" else float(v)


for r in csv.DictReader(open(os.path.join(EX, "summary.csv"), encoding="utf-8")):
    d = {k: (r[k] if k == "label" else num(r[k])) for k in r if k not in ("strategy",)}
    doc("data/mc/summary", KEY[r["strategy"]], d)

bins = {}
for r in csv.DictReader(open(os.path.join(EX, "hist.csv"), encoding="utf-8")):
    b = bins.setdefault(float(r["bin_lo"]), {"bin_lo": float(r["bin_lo"]), "bin_hi": float(r["bin_hi"])})
    b[KEY[r["strategy"]]] = float(r["share"])
for i, lo in enumerate(sorted(bins)):
    doc("data/mc/hist", f"b{i:02d}", bins[lo])

sl = {}
for r in csv.DictReader(open(os.path.join(EX, "by_slippage.csv"), encoding="utf-8")):
    s = sl.setdefault(float(r["slip_pct"]), {"slip_pct": float(r["slip_pct"])})
    s[KEY[r["strategy"]]] = float(r["median_ret"])
for i, k in enumerate(sorted(sl)):
    doc("data/mc/slip", f"s{i}", sl[k])

p = next(csv.DictReader(open(os.path.join(EX, "progress.csv"), encoding="utf-8")))
doc("data/mc/progress", "now", {"done": int(p["done"]), "total": int(p["total"]), "pct": float(p["pct"]), "updated_at": p["updated_at"]})

with open(os.path.join(OUT, "_writes.json"), "w", encoding="utf-8") as f:
    json.dump(writes, f, ensure_ascii=False)
print(len(writes), "docs")
