import json, sys, os
import pandas as pd, yfinance as yf
HERE=os.path.dirname(os.path.abspath(__file__))
cache=json.load(open(os.path.join(HERE,"..","backtest_cache.json"),encoding="utf-8"))
fb=["NVDA","TSLA","AAPL","AMD","PLTR","MSTR","COIN","SMCI","RKLB","IONQ","HIMS","SOFI","HOOD","RDDT","MRVL","MU"]
syms=list(dict.fromkeys(["QQQ"]+cache["universe"]+fb))
raw=yf.download([s.replace(".","-") for s in syms],period="60d",interval="5m",group_by="ticker",threads=True,progress=False,auto_adjust=False,prepost=False)
out={}
for s in syms:
    y=s.replace(".","-")
    if y not in set(raw.columns.get_level_values(0)): continue
    df=raw[y][["Open","High","Low","Close","Volume"]].dropna()
    if len(df)<100: continue
    df.index=df.index.tz_convert("America/New_York")
    out[s]=df
pd.to_pickle(out,os.path.join(HERE,"bars5m.pkl"))
print(len(syms),"requested",len(out),"saved", min(d.index[0] for d in out.values()), max(d.index[-1] for d in out.values()))
