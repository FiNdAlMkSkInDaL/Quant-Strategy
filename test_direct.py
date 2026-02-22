import requests, time

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
tickers = ["CSP1.L", "ISF.L", "EMIM.L", "SGLN.L", "IBTL.L", "CSH2.L"]

s = requests.Session()
s.headers["User-Agent"] = UA
s.get("https://fc.yahoo.com", timeout=5)
crumb = s.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=10).text
print(f"Crumb: {crumb}")

t0 = time.time()
for t in tickers:
    r = s.get(
        f"https://query2.finance.yahoo.com/v8/finance/chart/{t}",
        params={"period1": 1514764800, "period2": int(time.time()), "interval": "1d", "crumb": crumb},
        timeout=10,
    )
    d = r.json()["chart"]["result"][0]
    ts = d["timestamp"]
    close = d["indicators"]["quote"][0]["close"]
    print(f"  {t:10s} status={r.status_code}  {len(ts):>5} pts  last_close={close[-1]}")

elapsed = time.time() - t0
print(f"\nAll {len(tickers)} tickers downloaded in {elapsed:.1f}s — ZERO rate limits")
s.close()
