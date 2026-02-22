import requests, datetime as _dt, time
import pandas as pd

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
s = requests.Session()
s.headers["User-Agent"] = UA
s.get("https://fc.yahoo.com", timeout=5)
crumb = s.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=10).text

# Fetch SGLN.L full data
url = "https://query2.finance.yahoo.com/v8/finance/chart/SGLN.L"
p1 = int(_dt.datetime(2018, 1, 1).timestamp())
p2 = int(time.time())
r = s.get(url, params={"period1": p1, "period2": p2, "interval": "1d", "crumb": crumb}, timeout=10)
data = r.json()["chart"]["result"][0]
ts = data["timestamp"]
closes = data["indicators"]["quote"][0]["close"]
dates = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize()
sgln = pd.Series(closes, index=dates, name="SGLN.L").dropna()

# Find where the big jump is
pct = sgln.pct_change()
big_moves = pct[pct.abs() > 0.1].sort_values()
print("SGLN.L — biggest daily moves:")
print(big_moves.to_string())
print()

# Show the transition zone
if len(big_moves) > 0:
    worst_date = big_moves.index[0]
    start_show = max(0, sgln.index.get_loc(worst_date) - 5)
    end_show = min(len(sgln), sgln.index.get_loc(worst_date) + 6)
    print(f"Around {worst_date.date()}:")
    print(sgln.iloc[start_show:end_show].to_string())

# Also check all tickers around 2026-01-27 (the crash date)
print("\n\nAll tickers around 2026-01-26 to 2026-01-28:")
tickers = ["CSP1.L", "ISF.L", "EMIM.L", "SGLN.L", "IBTL.L", "CSH2.L"]
for tkr in tickers:
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{tkr}"
    r = s.get(url, params={"period1": p1, "period2": p2, "interval": "1d", "crumb": crumb}, timeout=10)
    data = r.json()["chart"]["result"][0]
    ts2 = data["timestamp"]
    cl = data["indicators"]["quote"][0]["close"]
    dates2 = pd.to_datetime(ts2, unit="s", utc=True).tz_localize(None).normalize()
    ser = pd.Series(cl, index=dates2, name=tkr).dropna()
    # Show around the crash date
    mask = (ser.index >= "2026-01-22") & (ser.index <= "2026-02-02")
    if mask.any():
        print(f"\n{tkr}:")
        print(ser[mask].to_string())

s.close()
