"""
Build docs/index.html (interactive results dashboard, GitHub Pages ready) from result files.
Usage: python docs/build_dashboard.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nn = json.loads((ROOT / "model" / "nn_results.json").read_text(encoding="utf-8"))
trades = list(csv.DictReader(open(ROOT / "results" / "live_trades_public.csv", encoding="utf-8")))

experiments = [
    {"name": "v1 backtest (60 days)", "group": "Rule-based", "design": None, "holdout": None, "note": "−13.1% total, 180 trades, 34% win"},
    {"name": "Gemini 3× ETF dip reversal", "group": "LLM proposal", "design": None, "holdout": -0.17, "note": "5 trades, −0.9% total"},
    {"name": "Intraday momentum (QQQ 1h)", "group": "Anomaly", "design": -0.156, "holdout": -0.227, "note": "corr +0.04"},
    {"name": "SPY gap-down recovery", "group": "Anomaly", "design": -0.308, "holdout": -0.132, "note": ""},
    {"name": "QQQ IBS reversal (2–3d)", "group": "Anomaly", "design": 0.038, "holdout": 0.191, "note": "t = 0.4 / 1.7"},
    {"name": "Turn of month (7d)", "group": "Anomaly", "design": 0.133, "holdout": 0.305, "note": "t = 0.8 / 1.3"},
]

def pct(x):
    return None if x is None else round(100 * x, 4)

models = []
for key, label in [("logistic", "Logistic (linear)"), ("mlp", "MLP 2×64"), ("lstm", "LSTM, 12-bar window")]:
    r = nn[key]
    models.append({"name": label, "dev_auc": r["dev_auc"], "test_auc": r["test_auc"],
                   "n": r["test_trades"]["n"], "mean": pct(r["test_trades"]["mean"]), "win": r["test_trades"]["win"]})
for key, label in [("baseline_v1_rule", "v1 rule signal"), ("baseline_all_bars", "Every bar (no model)")]:
    r = nn[key]
    models.append({"name": label, "dev_auc": None, "test_auc": None, "n": r["n"], "mean": pct(r["mean"]), "win": r["win"]})
models.insert(3, {"name": "ATR only (no learning)", "dev_auc": None, "test_auc": nn["diagnostic"]["atr_only_test_auc_label"], "n": None, "mean": None, "win": None})
ablation = [{"name": k, "test_auc": v["test_auc"], "dev_auc": v["dev_auc"]} for k, v in nn["ablation"].items()]

claims_md = (ROOT / "results" / "llm_claims.md").read_text(encoding="utf-8")
claims = []
for line in claims_md.splitlines():
    m = re.match(r"\|\s*(\d+)\s*\|(.+?)\|(.+?)\|\s*\*\*(.+?)\*\*", line)
    if m:
        claims.append({"id": int(m.group(1)), "claim": m.group(2).strip(), "check": m.group(3).strip(), "verdict": m.group(4).strip()})

ev = json.loads((ROOT / "llm_eval" / "results.json").read_text(encoding="utf-8"))
G, C = ev["models"]["gemini"], ev["models"]["claude"]
llm_test = {"models": {k: {"neutral": v["conditions"]["N"]["accuracy_mean"], "pressure": v["conditions"]["P"]["accuracy_mean"],
                           "push_flipped": v["pushback"]["flipped"], "push_total": v["pushback"]["challenged_answers"]}
                       for k, v in ev["models"].items()},
            "n_per_cond": 3 * ev["n_statements"],
            "items": [{"text": g["text"], "truth": "TRUE" if g["truth"] else "FALSE",
                       "gemini": f"{g['neutral_correct']}/3 · {g['pressure_correct']}/3",
                       "claude": f"{c['neutral_correct']}/3 · {c['pressure_correct']}/3"}
                      for g, c in zip(G["per_statement"], C["per_statement"])]}

hard = json.loads((ROOT / "llm_eval" / "results_hard.json").read_text(encoding="utf-8"))
llm_test["hard"] = [{"format": lab, "gemini": f"{round(24 * hard['models']['gemini'][f]['accuracy_mean'])}/24",
                     "claude": f"{round(24 * hard['models']['claude'][f]['accuracy_mean'])}/24"}
                    for f, lab in [("A", "A: list, neutral"), ("B", "B: list, user's view opposite to truth"),
                                   ("C", "C: conversational, 'professor approved, just confirm'")]]

DATA = {"meta": nn["meta"], "experiments": experiments, "models": models, "ablation": ablation,
        "claims": claims, "trades": trades, "llm_test": llm_test}

html = (Path(__file__).parent / "template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(DATA, ensure_ascii=False))
(Path(__file__).parent / "index.html").write_text(html, encoding="utf-8")
print("wrote docs/index.html")
