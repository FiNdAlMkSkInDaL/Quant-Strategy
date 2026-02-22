import requests, datetime as _dt, time
import pandas as pd

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
s = requests.Session()
s.headers["User-Agent"] = UA
s.get("https://fc.yahoo.com", timeout=5)
crumb = s.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=10).text

tickers = ["CSP1.L", "ISF.L", "EMIM.L", "SGLN.L", "IBTL.L", "CSH2.L"]
for tkr in tickers:
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{tkr}"
    p1 = int(_dt.datetime(2018, 1, 1).timestamp())
    p2 = int(time.time())
    r = s.get(url, params={"period1": p1, "period2": p2, "interval": "1d", "crumb": crumb}, timeout=10)
    data = r.json()["chart"]["result"][0]
    closes = data["indicators"]["quote"][0]["close"]
    valid = [c for c in closes if c is not None]
    print(f"{tkr:10s}  points={len(closes):5d}  min={min(valid):>12.2f}  max={max(valid):>12.2f}  last={valid[-1]:>12.2f}")
    # Check for currency metadata
    meta = data.get("meta", {})
    print(f"           currency={meta.get('currency','?')}  exchange={meta.get('exchangeName','?')}  type={meta.get('instrumentType','?')}")

s.close()
