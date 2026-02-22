"""Quick test of T212 API auth — paste your credentials directly."""
import requests

# PASTE your credentials here exactly as copied from Trading 212:
API_KEY    = "39383282ZpHbulCoWbBhfljQtDxrpDTxISYZI"
API_SECRET = "UieZFZfR1YjmEfDdIAdO9FOKHzEeb1vYZ1peeiJLNnY"

url = "https://demo.trading212.com/api/v0/equity/account/cash"

print(f"Testing auth against {url}")
print(f"  API Key : {API_KEY[:8]}...{API_KEY[-4:]}  (len={len(API_KEY)})")
print(f"  Secret  : {API_SECRET[:4]}...{API_SECRET[-4:]}  (len={len(API_SECRET)})")
print()

r = requests.get(url, auth=(API_KEY, API_SECRET))
print(f"  HTTP {r.status_code}")
print(f"  Body: {r.text[:300]}")

if r.status_code == 200:
    print("\n  ✅ SUCCESS — Auth works! Copy these into your .env file.")
else:
    print("\n  ❌ FAILED — Check your credentials are copy-pasted exactly.")
