"""Quick test: which Yahoo Finance data source works?"""
import requests, json, time

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

# ── Test 1: Direct v8 chart API via query2 ──
print("=" * 60)
print("Test 1: query2.finance.yahoo.com/v8/finance/chart")
try:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    # Need consent cookie first
    s.get("https://fc.yahoo.com", timeout=5)
    r = s.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=10)
    print(f"  Crumb: status={r.status_code}, val={repr(r.text[:50])}")
    crumb = r.text
    r2 = s.get("https://query2.finance.yahoo.com/v8/finance/chart/CSP1.L",
               params={"range": "5y", "interval": "1d", "crumb": crumb}, timeout=10)
    print(f"  Chart: status={r2.status_code}")
    if r2.status_code == 200:
        d = r2.json()
        ts = d["chart"]["result"][0]["timestamp"]
        print(f"  GOT {len(ts)} data points ✓")
    else:
        print(f"  Body: {r2.text[:200]}")
    s.close()
except Exception as e:
    print(f"  FAILED: {e}")

# ── Test 2: query1 endpoint ──
print("\n" + "=" * 60)
print("Test 2: query1.finance.yahoo.com/v8/finance/chart")
try:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    s.get("https://fc.yahoo.com", timeout=5)
    r = s.get("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=10)
    print(f"  Crumb: status={r.status_code}, val={repr(r.text[:50])}")
    crumb = r.text
    r2 = s.get("https://query1.finance.yahoo.com/v8/finance/chart/CSP1.L",
               params={"range": "5y", "interval": "1d", "crumb": crumb}, timeout=10)
    print(f"  Chart: status={r2.status_code}")
    if r2.status_code == 200:
        d = r2.json()
        ts = d["chart"]["result"][0]["timestamp"]
        print(f"  GOT {len(ts)} data points ✓")
    else:
        print(f"  Body: {r2.text[:200]}")
    s.close()
except Exception as e:
    print(f"  FAILED: {e}")

# ── Test 3: Yahoo v7 finance/download (CSV endpoint) ──
print("\n" + "=" * 60)
print("Test 3: query1.finance.yahoo.com/v7/finance/download (CSV)")
try:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    s.get("https://fc.yahoo.com", timeout=5)
    r = s.get("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=10)
    crumb = r.text
    params = {
        "period1": 1514764800,  # 2018-01-01
        "period2": int(time.time()),
        "interval": "1d",
        "events": "history",
        "crumb": crumb,
    }
    r2 = s.get("https://query1.finance.yahoo.com/v7/finance/download/CSP1.L",
               params=params, timeout=10)
    print(f"  Status: {r2.status_code}")
    if r2.status_code == 200:
        lines = r2.text.strip().split("\n")
        print(f"  GOT {len(lines)-1} rows ✓")
        print(f"  Header: {lines[0]}")
        print(f"  Last:   {lines[-1]}")
    else:
        print(f"  Body: {r2.text[:200]}")
    s.close()
except Exception as e:
    print(f"  FAILED: {e}")

print("\n" + "=" * 60)
print("Done.")
