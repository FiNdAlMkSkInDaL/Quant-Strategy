"""
Deep History Realism Stress Test
=================================
Validates the Asymmetric Circuit Breaker strategy against 2007–Present
US-proxy data to guarantee no overfit to the 2018-2026 regime.

Uses dynamic daily frictions (^IRX-linked borrow cost) and precise
path-dependent execution logic with zero lookahead bias.

Universe (US Proxies):
    SPY (S&P 500), QQQ (Nasdaq), GLD (Gold), TLT (Long Treasuries),
    DBC (Commodities), BIL (Cash Proxy).
Rate Proxy:
    ^IRX (13-Week Treasury Bill Yield) → decimal = yield / 100.

Synthetic Leverage:
    SPY_2X  = 2× daily SPY return − daily borrow cost − leveraged TER
    QQQ_2X  = 2× daily QQQ return − daily borrow cost − leveraged TER
    Defensive assets (GLD, TLT, DBC) daily return − standard TER

Execution:
    Monthly Rebalance + Daily Circuit Breaker (identical logic to baseline).
    Friction = 0.15% on turned-over portfolio fraction.

Output:
    stress_test_summary.csv, stress_test_signals.csv,
    deep_history_equity_curve.png
"""

from __future__ import annotations
import os, sys, time, warnings, pathlib, random, datetime as _dt
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ──────────────────────────────────────────────
# 0.  OUTPUT FOLDER
# ──────────────────────────────────────────────
OUT_DIR = pathlib.Path(r"C:\Users\finph\Python\Quant")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# 1.  CONFIGURATION
# ──────────────────────────────────────────────
# US proxy base tickers
BASE_TICKERS = ["SPY", "QQQ", "GLD", "TLT", "DBC", "BIL"]
RATE_TICKER  = "^IRX"          # 13-Week T-Bill yield
CASH_PROXY   = "BIL"
BENCHMARK    = "SPY"           # 1× S&P 500 baseline for comparison

# Synthetic leverage parameters (dynamic — borrow cost set daily via ^IRX)
LEVERAGE_FACTOR    = 2.0
SPREAD_OVER_IRX    = 0.015     # 150 bps spread above risk-free for borrowing
LEV_TER_ANNUAL     = 0.0075    # Leveraged ETF expense ratio (75 bps)
STD_TER_ANNUAL     = 0.0010    # Standard ETF expense ratio (10 bps)

# After synthesis the core universe replaces the 1× equity tickers
CORE_UNIVERSE = ["SPY_2X", "QQQ_2X", "GLD", "TLT", "DBC"]

# Dual-Horizon look-backs (trading days)
PRIMARY_MOM_DAYS = 84          # 4 months
VETO_DAYS        = 21          # 1 month

# SMA & Circuit-Breaker thresholds
SMA_WINDOW       = 100
RIPCORD_MULT     = 0.97        # daily circuit-breaker sell trigger
REENTRY_MULT     = 1.01        # monthly rebalance eligibility threshold

# Friction
TRANSACTION_COST = 0.0015      # 15 bps per unit of turnover

# Top-N allocation
TOP_N = 2

# Deep history window
START_DATE     = "2006-06-01"  # extra runway for SMA warm-up before 2007
END_DATE       = "2026-02-21"
BACKTEST_START = "2007-01-01"

# ──────────────────────────────────────────────
# 2.  ROBUST DATA DOWNLOAD  (direct Yahoo v8 chart API)
# ──────────────────────────────────────────────
_YAHOO_BASE = "https://query2.finance.yahoo.com"
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def _yahoo_session() -> tuple[requests.Session, str]:
    """Create an authenticated Yahoo Finance session with a valid crumb."""
    s = requests.Session()
    s.headers["User-Agent"] = _UA
    s.get("https://fc.yahoo.com", timeout=10)
    r = s.get(f"{_YAHOO_BASE}/v1/test/getcrumb", timeout=10)
    r.raise_for_status()
    crumb = r.text.strip()
    if not crumb:
        raise RuntimeError("Yahoo returned an empty crumb — check your network / VPN")
    return s, crumb


def _fetch_chart(session: requests.Session, crumb: str,
                 ticker: str, start: str, end: str) -> pd.Series:
    """Fetch daily close prices for one ticker via Yahoo v8 chart API."""
    period1 = int(_dt.datetime.strptime(start, "%Y-%m-%d").timestamp())
    period2 = int(_dt.datetime.strptime(end,   "%Y-%m-%d").timestamp())

    url = f"{_YAHOO_BASE}/v8/finance/chart/{ticker}"
    params = {
        "period1":  period1,
        "period2":  period2,
        "interval": "1d",
        "crumb":    crumb,
    }

    r = session.get(url, params=params, timeout=15)
    if r.status_code == 429:
        wait = int(r.headers.get("Retry-After", 30))
        print(f"  {ticker}: 429 — sleeping {wait}s …", flush=True)
        time.sleep(wait)
        r = session.get(url, params=params, timeout=15)

    r.raise_for_status()
    data = r.json()

    result = data["chart"]["result"]
    if not result:
        raise ValueError(f"Yahoo returned no data for {ticker}")

    chart = result[0]
    timestamps = chart["timestamp"]
    closes     = chart["indicators"]["quote"][0]["close"]

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize()
    series = pd.Series(closes, index=dates, name=ticker, dtype=float)
    return series.dropna()


def download_all(tickers: list[str], start: str, end: str,
                 max_retries: int = 3) -> pd.DataFrame:
    """Download close prices for all tickers via Yahoo's v8 chart API."""
    for attempt in range(1, max_retries + 1):
        try:
            session, crumb = _yahoo_session()
            print(f"  Session ready (crumb={crumb[:8]}…), fetching {len(tickers)} tickers …",
                  flush=True)
            t0 = time.time()
            series_list = []
            for tkr in tickers:
                s = _fetch_chart(session, crumb, tkr, start, end)
                print(f"    {tkr:<10} {len(s):>5} days", flush=True)
                series_list.append(s)
                time.sleep(0.3)          # polite delay
            elapsed = time.time() - t0
            print(f"  All downloaded in {elapsed:.1f}s ✓", flush=True)
            session.close()
            return pd.concat(series_list, axis=1)
        except Exception as exc:
            wait = 2 ** attempt + random.uniform(0, 2)
            print(f"  Attempt {attempt} failed: {exc}. Retrying in {wait:.0f}s …",
                  flush=True)
            time.sleep(wait)

    print("✗ Could not download data after all retries.")
    sys.exit(1)


# ══════════════════════════════════════════════
#           M A I N   E X E C U T I O N
# ══════════════════════════════════════════════
print("=" * 70)
print(" Deep History Realism Stress Test")
print(" Asymmetric Circuit Breaker  ·  2007–Present  ·  US Proxies")
print(" Dynamic ^IRX-linked borrow cost  ·  Path-dependent daily frictions")
print("=" * 70)

# ──────────────────────────────────────────────
# 2a. DOWNLOAD ALL DATA (base tickers + rate proxy)
# ──────────────────────────────────────────────
print("\nDownloading price data (deep history) …", flush=True)
all_download_tickers = BASE_TICKERS + [RATE_TICKER]
prices_raw = download_all(all_download_tickers, START_DATE, END_DATE)

# Normalise index to tz-naive daily dates
prices_raw.index = pd.to_datetime(prices_raw.index).tz_localize(None).normalize()

# ──────────────────────────────────────────────
# 2b. REPAIR UNIT / CURRENCY CHANGES
# ──────────────────────────────────────────────
def _repair_unit_changes(series: pd.Series, name: str,
                         threshold: float = 0.50) -> pd.Series:
    """Detect and fix large discontinuities caused by unit/currency changes."""
    s = series.copy()
    ratios = s / s.shift(1)
    for idx in ratios.index:
        r = ratios.at[idx]
        if pd.isna(r) or r == 0:
            continue
        if r < (1 - threshold) or r > (1 + threshold * 2):
            correction = 1 / r
            for clean in [100, 0.01, 10, 0.1, 1000, 0.001]:
                if 0.8 < (correction / clean) < 1.2:
                    correction = clean
                    break
            print(f"  ⚠ {name}: unit change on {idx.date()} "
                  f"(ratio={r:.4f}), rescaling subsequent prices ×{correction:.0f}",
                  flush=True)
            s.loc[idx:] *= correction
            ratios = s / s.shift(1)
    return s


# Only repair base price tickers, not the yield (^IRX)
for col in BASE_TICKERS:
    if col in prices_raw.columns:
        prices_raw[col] = _repair_unit_changes(prices_raw[col].dropna(), col)

# Forward-fill the rate proxy (^IRX) — yields can have gaps on holidays
prices_raw[RATE_TICKER] = prices_raw[RATE_TICKER].ffill()
prices_raw = prices_raw.ffill().bfill().dropna()

if prices_raw.empty:
    print("ERROR: price matrix is empty after cleaning.")
    sys.exit(1)

print(f"\nRaw price matrix : {prices_raw.shape[0]} days  ×  {prices_raw.shape[1]} tickers")
print(f"Date range       : {prices_raw.index[0].date()}  →  {prices_raw.index[-1].date()}\n")

# ──────────────────────────────────────────────
# 2c. EXTRACT RATE PROXY  (^IRX → decimal)
# ──────────────────────────────────────────────
# ^IRX is quoted as a percentage (e.g. 5.25 means 5.25%)
# Convert to decimal: 5.25 → 0.0525
irx_decimal = prices_raw[RATE_TICKER] / 100.0

# Clamp to sane bounds [0, 0.20] — protects against bad data
irx_decimal = irx_decimal.clip(lower=0.0, upper=0.20)

print(f"^IRX rate range  : {irx_decimal.min():.4f} – {irx_decimal.max():.4f} "
      f"(mean={irx_decimal.mean():.4f})")

# Daily dynamic borrow cost and TER drag
daily_borrow_cost = (irx_decimal + SPREAD_OVER_IRX) / 252.0
daily_lev_ter     = LEV_TER_ANNUAL / 252.0
daily_std_ter     = STD_TER_ANNUAL / 252.0

print(f"Dynamic daily borrow cost : min={daily_borrow_cost.min():.6f}, "
      f"max={daily_borrow_cost.max():.6f}, mean={daily_borrow_cost.mean():.6f}")
print(f"Leveraged TER drag (daily): {daily_lev_ter:.6f}")
print(f"Standard TER drag  (daily): {daily_std_ter:.6f}\n")

# ──────────────────────────────────────────────
# 2d. SYNTHETIC LEVERAGED ASSET CREATION (DYNAMIC DRAG)
# ──────────────────────────────────────────────
print("Constructing synthetic 2× leveraged assets (dynamic drag) …", flush=True)

daily_ret_raw = prices_raw[BASE_TICKERS].pct_change()

# --- SPY_2X and QQQ_2X: dynamic borrow cost + leveraged TER ---
for base_tkr, synth_name in [("SPY", "SPY_2X"), ("QQQ", "QQQ_2X")]:
    base_daily_ret = daily_ret_raw[base_tkr]
    # SPY_2X Daily Return = (SPY_Daily_Ret × 2) − Daily_Borrow_Cost − Lev_TER
    lev_daily_ret = (base_daily_ret * LEVERAGE_FACTOR) - daily_borrow_cost - daily_lev_ter

    synth_price = pd.Series(np.nan, index=prices_raw.index, name=synth_name)
    synth_price.iloc[0] = 100.0
    for i in range(1, len(synth_price)):
        r = lev_daily_ret.iloc[i]
        if pd.isna(r):
            synth_price.iloc[i] = synth_price.iloc[i - 1]
        else:
            synth_price.iloc[i] = synth_price.iloc[i - 1] * (1 + r)

    prices_raw[synth_name] = synth_price
    final_px = synth_price.iloc[-1]
    avg_borrow = daily_borrow_cost.mean() * 252
    print(f"  {synth_name}: start=100.00, end={final_px:,.2f}  "
          f"(avg ann. borrow cost ≈ {avg_borrow:.2%})", flush=True)

# --- Defensive assets: standard TER drag ---
for def_tkr in ["GLD", "TLT", "DBC"]:
    base_daily_ret = daily_ret_raw[def_tkr]
    adj_daily_ret = base_daily_ret - daily_std_ter

    adj_price = pd.Series(np.nan, index=prices_raw.index, name=def_tkr + "_adj")
    adj_price.iloc[0] = 100.0
    for i in range(1, len(adj_price)):
        r = adj_daily_ret.iloc[i]
        if pd.isna(r):
            adj_price.iloc[i] = adj_price.iloc[i - 1]
        else:
            adj_price.iloc[i] = adj_price.iloc[i - 1] * (1 + r)

    # Overwrite the raw price with the TER-adjusted synthetic price
    prices_raw[def_tkr] = adj_price
    final_px = adj_price.iloc[-1]
    print(f"  {def_tkr} (TER-adj): start=100.00, end={final_px:,.2f}  "
          f"(TER = {STD_TER_ANNUAL:.2%} p.a.)", flush=True)

# BIL stays as-is (cash proxy — negligible drag already embedded)
# Normalise BIL to start at 100 for consistent scaling
bil_first_valid = prices_raw["BIL"].dropna().iloc[0]
prices_raw["BIL"] = prices_raw["BIL"] / bil_first_valid * 100.0

# Build the unified prices DataFrame with all assets we need
ALL_ASSETS = CORE_UNIVERSE + [CASH_PROXY]
prices = prices_raw[ALL_ASSETS].copy()

print(f"\nFinal price matrix : {prices.shape[0]} days  ×  {prices.shape[1]} assets")
print(f"Assets             : {', '.join(prices.columns.tolist())}\n")

# ──────────────────────────────────────────────
# 3.  PRE-COMPUTE INDICATORS  (vectorised, no lookahead)
# ──────────────────────────────────────────────
daily_ret_all = prices.pct_change()

# 3a. Primary Return: 4-month (84 day) return
primary_return = prices / prices.shift(PRIMARY_MOM_DAYS) - 1.0

# 3b. Primary Volatility: annualised std of daily returns over 84-day window
primary_volatility = daily_ret_all[CORE_UNIVERSE].rolling(PRIMARY_MOM_DAYS).std() * np.sqrt(252)

# 3c. Momentum Score = Primary_Return / Primary_Volatility
momentum_score = primary_return[CORE_UNIVERSE] / primary_volatility
momentum_score = momentum_score.replace([np.inf, -np.inf], 0.0).fillna(0.0)

# 3d. Short-Term Veto: 1-month (21 day) return
short_term_ret = prices / prices.shift(VETO_DAYS) - 1.0

# 3e. 100-day SMA for Core Universe
sma_100 = prices[CORE_UNIVERSE].rolling(SMA_WINDOW).mean()

print("All base metrics computed ✓\n")

# ──────────────────────────────────────────────
# 4.  IDENTIFY MONTH-END TRADING DAYS
# ──────────────────────────────────────────────
month_ends_full = prices.groupby(prices.index.to_period("M")).tail(1).index
month_end_set   = set(month_ends_full)          # O(1) lookup per day

min_lookback   = max(PRIMARY_MOM_DAYS, SMA_WINDOW)
earliest_valid = max(prices.index[min_lookback], pd.Timestamp(BACKTEST_START))

# Active trading days for the backtest
active_days = prices.index[prices.index >= earliest_valid]

print(f"Backtest window    : {active_days[0].date()} → {active_days[-1].date()}")
print(f"Active trading days: {len(active_days)}\n")

# ══════════════════════════════════════════════
# 5.  ASYMMETRIC EXECUTION ENGINE  (day-by-day)
# ══════════════════════════════════════════════
print("Running Asymmetric Execution Engine (day-by-day) …", flush=True)

# State variables
current_holdings: dict[str, float] = {}     # ticker → weight
equity = 1.0                                 # portfolio value (growth of $1)
equity_series: list[tuple[pd.Timestamp, float]] = []

# Track which assets were circuit-broken this month (frozen in BIL)
cb_frozen_this_month: set[str] = set()
current_month_period: pd.Period | None = None

# Event logs
monthly_records:  list[dict] = []           # monthly rebalance log
cb_records:       list[dict] = []           # circuit-breaker event log
all_day_records:  list[dict] = []           # daily return log

total_cb_fires = 0

for dt in active_days:
    is_month_end = dt in month_end_set
    dt_period = dt.to_period("M")

    # Reset CB-frozen set when we enter a new month
    if current_month_period is None or dt_period != current_month_period:
        cb_frozen_this_month = set()
        current_month_period = dt_period

    # ── Daily portfolio return (before any trades) ──
    port_ret = 0.0
    for tkr, w in current_holdings.items():
        r = daily_ret_all.at[dt, tkr]
        if pd.notna(r):
            port_ret += w * r

    # Apply daily return to equity
    equity *= (1 + port_ret)

    # ─────────────────────────────────────────
    # A)  DAILY CIRCUIT BREAKER  (non-month-end days only)
    # ─────────────────────────────────────────
    if not is_month_end and current_holdings:
        assets_to_ripcord: list[str] = []

        for tkr in list(current_holdings.keys()):
            if tkr == CASH_PROXY:
                continue
            if tkr in cb_frozen_this_month:
                continue                   # already sold this month
            sma_val = sma_100.at[dt, tkr] if tkr in sma_100.columns else np.nan
            px_val  = prices.at[dt, tkr]
            if pd.isna(sma_val) or pd.isna(px_val):
                continue
            ripcord_level = sma_val * RIPCORD_MULT
            if px_val < ripcord_level:
                assets_to_ripcord.append(tkr)

        for tkr in assets_to_ripcord:
            w = current_holdings.pop(tkr)
            # Apply friction on the emergency trade
            friction_cost = TRANSACTION_COST * w
            equity *= (1 - friction_cost)
            # Reallocate weight to cash for remainder of month
            current_holdings[CASH_PROXY] = current_holdings.get(CASH_PROXY, 0.0) + w
            cb_frozen_this_month.add(tkr)
            total_cb_fires += 1

            sma_val = sma_100.at[dt, tkr]
            px_val  = prices.at[dt, tkr]
            cb_records.append({
                "date":          dt,
                "asset":         tkr,
                "weight_sold":   w,
                "price":         px_val,
                "sma100":        sma_val,
                "ripcord_level": sma_val * RIPCORD_MULT,
                "gap_pct":       (px_val / sma_val - 1) * 100,
                "friction":      friction_cost,
                "equity_after":  equity,
            })
            print(f"  ⚡ CB {dt.date()} | SELL {tkr} ({w:.0%}) → BIL | "
                  f"Px={px_val:.2f} < Ripcord={sma_val * RIPCORD_MULT:.2f} | "
                  f"Friction={friction_cost:.4f}", flush=True)

    # ─────────────────────────────────────────
    # B)  MONTHLY REBALANCE  (last trading day of month)
    # ─────────────────────────────────────────
    if is_month_end:
        # ── Eligibility: Price > SMA100 × 1.01  AND  1m Return > 0 ──
        eligible: list[tuple[str, float]] = []
        eligibility_detail: dict[str, str] = {}

        for tkr in CORE_UNIVERSE:
            px_val   = prices.at[dt, tkr]
            sma_val  = sma_100.at[dt, tkr] if tkr in sma_100.columns else np.nan
            veto_ret = short_term_ret.at[dt, tkr]
            m_score  = momentum_score.at[dt, tkr]

            if pd.isna(sma_val) or pd.isna(px_val) or pd.isna(veto_ret):
                eligibility_detail[tkr] = "NO (insufficient data)"
                continue

            entry_level = sma_val * REENTRY_MULT
            if px_val <= entry_level:
                eligibility_detail[tkr] = f"NO (price {px_val:.2f} <= {entry_level:.2f})"
                continue

            if veto_ret <= 0:
                eligibility_detail[tkr] = f"NO (veto: 1m ret={veto_ret:+.2%})"
                continue

            eligible.append((tkr, m_score))
            eligibility_detail[tkr] = "YES"

        # ── Rank by Momentum_Score descending ──
        eligible.sort(key=lambda x: x[1], reverse=True)

        # ── Target Allocation: Top-2 Equal Weight ──
        target_alloc: dict[str, float] = {}
        if len(eligible) >= TOP_N:
            for rank in range(TOP_N):
                target_alloc[eligible[rank][0]] = 1.0 / TOP_N
        elif len(eligible) == 1:
            target_alloc[eligible[0][0]] = 0.50
            target_alloc[CASH_PROXY]     = 0.50
        else:
            target_alloc[CASH_PROXY] = 1.00

        # ── Turnover: friction on changed portion ──
        all_tickers_set = set(list(target_alloc.keys()) + list(current_holdings.keys()))
        turnover = 0.0
        for tkr in all_tickers_set:
            old_w = current_holdings.get(tkr, 0.0)
            new_w = target_alloc.get(tkr, 0.0)
            turnover += abs(new_w - old_w)
        fraction_changed = turnover / 2.0

        # No friction on the very first allocation
        if current_holdings:
            friction_cost = TRANSACTION_COST * fraction_changed
        else:
            friction_cost = 0.0

        equity *= (1 - friction_cost)

        # Update holdings
        prev_holdings = current_holdings.copy()
        current_holdings = target_alloc.copy()

        # Clear CB frozen set at month-end (new month starts fresh)
        cb_frozen_this_month = set()

        # ── Log monthly record ──
        rec = {
            "date":             dt,
            "n_eligible":       len(eligible),
            "allocations":      target_alloc,
            "prev_holdings":    prev_holdings,
            "turnover":         turnover,
            "fraction_changed": fraction_changed,
            "friction_applied": friction_cost,
            "equity_after":     equity,
        }
        for tkr in CORE_UNIVERSE:
            rec[f"{tkr}_price"]     = prices.at[dt, tkr]
            rec[f"{tkr}_sma100"]    = sma_100.at[dt, tkr] if tkr in sma_100.columns else np.nan
            rec[f"{tkr}_4m_ret"]    = primary_return.at[dt, tkr]
            rec[f"{tkr}_4m_vol"]    = primary_volatility.at[dt, tkr]
            rec[f"{tkr}_mom_score"] = momentum_score.at[dt, tkr]
            rec[f"{tkr}_1m_ret"]    = short_term_ret.at[dt, tkr]
            rec[f"{tkr}_elig"]      = eligibility_detail.get(tkr, "")
        monthly_records.append(rec)

    # ── Record equity for this day ──
    equity_series.append((dt, equity))
    all_day_records.append({
        "date":     dt,
        "equity":   equity,
        "port_ret": port_ret,
        "holdings": dict(current_holdings),
        "is_month_end": is_month_end,
    })

print(f"\n  Engine complete. Circuit breaker fired {total_cb_fires} times across "
      f"{len(active_days)} trading days.\n")

# ──────────────────────────────────────────────
# 6.  BUILD RESULT DATAFRAMES
# ──────────────────────────────────────────────
signals = pd.DataFrame(monthly_records).set_index("date")
cb_log  = pd.DataFrame(cb_records)
if not cb_log.empty:
    cb_log = cb_log.set_index("date")

equity_df = pd.DataFrame(equity_series, columns=["date", "equity"]).set_index("date")
strategy_equity = equity_df["equity"]

# Daily returns from equity curve
strategy_daily = strategy_equity.pct_change().fillna(0.0)

# ──────────────────────────────────────────────
# 6b. PRINT MONTHLY SIGNAL TABLE  (last 24 months)
# ──────────────────────────────────────────────
print("Monthly Signal Table (last 24 months):")
sig_disp = signals.copy()
sig_disp["alloc_str"] = sig_disp["allocations"].apply(
    lambda d: " | ".join(f"{k}:{v:.0%}" for k, v in sorted(d.items())))
sig_disp["prev_str"] = sig_disp["prev_holdings"].apply(
    lambda d: " | ".join(f"{k}:{v:.0%}" for k, v in sorted(d.items())) if d else "—")
sig_disp["friction"] = sig_disp["friction_applied"].apply(lambda x: f"{x:.4f}")
disp_cols = ["n_eligible", "alloc_str", "prev_str", "fraction_changed", "friction"]
print(sig_disp[disp_cols].tail(24).to_string())
print()

# Eligibility distribution
elig_counts = signals["n_eligible"].value_counts().sort_index()
print("Eligibility Distribution:")
for n, count in elig_counts.items():
    pct = count / len(signals)
    if n == 0:
        label = "0 eligible → 100% Cash"
    elif n == 1:
        label = "1 eligible → 50% asset + 50% Cash"
    else:
        label = f"{n} eligible → Top-2 equal weight"
    print(f"  {label:<40} {count:>4} months ({pct:.1%})")

n_friction_months = (signals["friction_applied"] > 0).sum()
total_friction_monthly = signals["friction_applied"].sum()
total_friction_cb = cb_log["friction"].sum() if not cb_log.empty else 0.0
print(f"\nMonthly friction events : {n_friction_months} / {len(signals)} months")
print(f"Monthly friction cost   : {total_friction_monthly:.4f} ({total_friction_monthly:.2%})")
print(f"Circuit-breaker fires   : {total_cb_fires}")
print(f"Circuit-breaker friction: {total_friction_cb:.4f} ({total_friction_cb:.2%})")
print(f"Total friction cost     : {total_friction_monthly + total_friction_cb:.4f} "
      f"({total_friction_monthly + total_friction_cb:.2%})")
print()

if not cb_log.empty:
    print(f"Circuit-Breaker Event Log ({len(cb_log)} events):")
    print(cb_log.to_string())
    print()

# ──────────────────────────────────────────────
# 7.  BASELINE: Buy-and-Hold 1× SPY
# ──────────────────────────────────────────────
# Use raw SPY prices (not the TER-adjusted version) as the benchmark
spy_raw_prices = download_all(["SPY"], START_DATE, END_DATE)
spy_raw_prices.index = pd.to_datetime(spy_raw_prices.index).tz_localize(None).normalize()
baseline_raw_ret = spy_raw_prices["SPY"].pct_change()
baseline_daily   = baseline_raw_ret.reindex(strategy_equity.index).fillna(0.0)
baseline_equity  = (1 + baseline_daily).cumprod()

# ──────────────────────────────────────────────
# 8.  PERFORMANCE METRICS
# ──────────────────────────────────────────────
def calc_metrics(daily_returns: pd.Series) -> dict:
    """CAGR, Max Drawdown, annualised Sharpe (Rf = 0)."""
    eq = (1 + daily_returns).cumprod()
    n_years = len(daily_returns) / 252
    if n_years <= 0:
        return {"CAGR": 0.0, "Max Drawdown": 0.0, "Sharpe Ratio": 0.0}

    total_ret = eq.iloc[-1]
    cagr = total_ret ** (1 / n_years) - 1

    running_max = eq.cummax()
    drawdowns   = (eq - running_max) / running_max
    max_dd      = drawdowns.min()

    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)
              if daily_returns.std() > 0 else 0.0)

    return {"CAGR": cagr, "Max Drawdown": max_dd, "Sharpe Ratio": sharpe}


strat_m = calc_metrics(strategy_daily)
base_m  = calc_metrics(baseline_daily)

# ── Sub-period analysis (GFC, Recovery, COVID, Post-COVID) ──
SUBPERIODS = {
    "GFC (2007-2009)":            ("2007-01-01", "2009-12-31"),
    "Recovery (2010-2014)":       ("2010-01-01", "2014-12-31"),
    "Bull Run (2015-2019)":       ("2015-01-01", "2019-12-31"),
    "COVID & Post (2020-2022)":   ("2020-01-01", "2022-12-31"),
    "Recent (2023-Present)":      ("2023-01-01", END_DATE),
    "Full Period (2007-Present)": (BACKTEST_START, END_DATE),
}

print("\n" + "=" * 90)
print(f"{'PERIOD':<30} {'STRAT CAGR':>12} {'SPY CAGR':>12} "
      f"{'STRAT MDD':>12} {'SPY MDD':>12} {'STRAT SR':>10} {'SPY SR':>10}")
print("-" * 90)

subperiod_results = []
for label, (sd, ed) in SUBPERIODS.items():
    mask = (strategy_daily.index >= pd.Timestamp(sd)) & (strategy_daily.index <= pd.Timestamp(ed))
    s_sub = strategy_daily[mask]
    b_sub = baseline_daily[mask]
    if len(s_sub) < 30:
        continue
    sm = calc_metrics(s_sub)
    bm = calc_metrics(b_sub)
    print(f"{label:<30} {sm['CAGR']:>11.2%} {bm['CAGR']:>11.2%} "
          f"{sm['Max Drawdown']:>11.2%} {bm['Max Drawdown']:>11.2%} "
          f"{sm['Sharpe Ratio']:>10.2f} {bm['Sharpe Ratio']:>10.2f}")
    subperiod_results.append({
        "Period": label,
        "Strategy_CAGR": sm["CAGR"],
        "SPY_CAGR": bm["CAGR"],
        "Strategy_MaxDD": sm["Max Drawdown"],
        "SPY_MaxDD": bm["Max Drawdown"],
        "Strategy_Sharpe": sm["Sharpe Ratio"],
        "SPY_Sharpe": bm["Sharpe Ratio"],
    })

print("=" * 90)
print()

# ── Full period headline ──
hdr = f"{'METRIC':<20} {'STRATEGY (2× CB)':>18} {'B&H SPY 1×':>15}"
sep = "=" * len(hdr)
print(sep)
print(hdr)
print("-" * len(hdr))
for k in strat_m:
    sv, bv = strat_m[k], base_m[k]
    if k in ("CAGR", "Max Drawdown"):
        print(f"{k:<20} {sv:>17.2%} {bv:>14.2%}")
    else:
        print(f"{k:<20} {sv:>18.2f} {bv:>15.2f}")
print(sep)
print(f"  (Strategy includes 0.15% friction + dynamic ^IRX-linked borrow cost "
      f"+ {LEV_TER_ANNUAL:.2%} leveraged TER)")
print(f"  (Defensive assets carry {STD_TER_ANNUAL:.2%} standard TER)")
print(f"  (Circuit-breaker ripcord @ {RIPCORD_MULT:.0%} × SMA100, "
      f"re-entry @ {REENTRY_MULT:.0%} × SMA100)")
print()

# ──────────────────────────────────────────────
# 9.  EQUITY CURVE PLOT  →  deep_history_equity_curve.png
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[3, 1],
                         sharex=True, gridspec_kw={"hspace": 0.08})

# --- Top panel: equity curves ---
ax = axes[0]
ax.plot(strategy_equity.index, strategy_equity.values,
        label="Asymmetric CB  ·  Synth 2× Deep History", lw=1.8, color="#0077b6")
ax.plot(baseline_equity.index, baseline_equity.values,
        label="Buy & Hold SPY (1× S&P 500)", lw=1.4, color="#d62728", alpha=0.75)
ax.fill_between(strategy_equity.index, strategy_equity.values,
                alpha=0.08, color="#0077b6")

# Shade months where Cash is held (from monthly rebalances)
for i in range(len(signals)):
    alloc = signals["allocations"].iloc[i]
    cash_wt = alloc.get(CASH_PROXY, 0.0)
    if cash_wt > 0:
        start_dt = signals.index[i]
        end_dt = signals.index[i + 1] if i + 1 < len(signals) else prices.index[-1]
        alpha_shade = 0.12 if cash_wt < 1.0 else 0.22
        ax.axvspan(start_dt, end_dt, alpha=alpha_shade, color="#ff6b6b", zorder=0)

# Shade notable stress periods
stress_zones = [
    ("2007-10-01", "2009-03-31", "GFC", "#000000"),
    ("2020-02-15", "2020-04-15", "COVID", "#6a0dad"),
    ("2022-01-01", "2022-10-15", "2022 Bear", "#8B4513"),
]
for sz_start, sz_end, sz_label, sz_color in stress_zones:
    ax.axvspan(pd.Timestamp(sz_start), pd.Timestamp(sz_end),
               alpha=0.06, color=sz_color, zorder=0)
    mid_dt = pd.Timestamp(sz_start) + (pd.Timestamp(sz_end) - pd.Timestamp(sz_start)) / 2
    ax.annotate(sz_label, xy=(mid_dt, ax.get_ylim()[0]),
                fontsize=7, color=sz_color, alpha=0.7, ha="center",
                xytext=(0, 5), textcoords="offset points")

# Mark circuit-breaker events with prominent markers
if not cb_log.empty:
    for cb_dt in cb_log.index.unique():
        if cb_dt in strategy_equity.index:
            ax.plot(cb_dt, strategy_equity.at[cb_dt],
                    "X", color="#ff0000", markersize=6, alpha=0.75, zorder=6)

ax.set_title("Deep History Realism Stress Test\n"
             "Asymmetric CB  ·  Synth 2× Lev  ·  US Proxies  ·  2007–Present\n"
             f"(Dynamic ^IRX Borrow  |  Lev TER = {LEV_TER_ANNUAL:.2%}  |  "
             f"Friction = {TRANSACTION_COST:.2%}  |  "
             f"Ripcord = {RIPCORD_MULT:.0%}×SMA  |  Re-entry = {REENTRY_MULT:.0%}×SMA)",
             fontsize=11, fontweight="bold", pad=12)
ax.set_ylabel("Growth of $1", fontsize=11)

# Custom legend
cash_full_patch = Patch(facecolor="#ff6b6b", alpha=0.22, label="100% Cash Regime")
cash_half_patch = Patch(facecolor="#ff6b6b", alpha=0.12, label="Partial Cash Regime")
cb_marker       = Line2D([0], [0], marker="X", color="#ff0000", linestyle="None",
                          markersize=7, label="Circuit-Breaker Fire")
gfc_patch       = Patch(facecolor="#000000", alpha=0.06, label="GFC / COVID / Bear Zone")

handles, labels = ax.get_legend_handles_labels()
handles.extend([cash_full_patch, cash_half_patch, cb_marker, gfc_patch])
ax.legend(handles=handles, loc="upper left", fontsize=8.5, framealpha=0.9)
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"${y:,.2f}"))
ax.set_yscale("log")
ax.grid(True, ls="--", alpha=0.35)

# Annotate final values
ax.annotate(f"${strategy_equity.iloc[-1]:,.2f}",
            xy=(strategy_equity.index[-1], strategy_equity.iloc[-1]),
            fontsize=10, fontweight="bold", color="#0077b6",
            xytext=(10, 5), textcoords="offset points")
ax.annotate(f"${baseline_equity.iloc[-1]:,.2f}",
            xy=(baseline_equity.index[-1], baseline_equity.iloc[-1]),
            fontsize=10, fontweight="bold", color="#d62728",
            xytext=(10, -12), textcoords="offset points")

# --- Bottom panel: drawdown ---
ax2 = axes[1]
eq_s = (1 + strategy_daily).cumprod()
dd_s = (eq_s - eq_s.cummax()) / eq_s.cummax()
eq_b = (1 + baseline_daily).cumprod()
dd_b = (eq_b - eq_b.cummax()) / eq_b.cummax()

ax2.fill_between(dd_s.index, dd_s.values, 0, alpha=0.45, color="#0077b6",
                 label="Strategy DD")
ax2.fill_between(dd_b.index, dd_b.values, 0, alpha=0.35, color="#d62728",
                 label="SPY B&H DD")

# Highlight CB fires on drawdown panel too
if not cb_log.empty:
    for cb_dt in cb_log.index.unique():
        if cb_dt in dd_s.index:
            ax2.axvline(cb_dt, color="#ff0000", alpha=0.25, lw=0.6, zorder=0)

ax2.set_ylabel("Drawdown", fontsize=10)
ax2.set_xlabel("")
ax2.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
ax2.grid(True, ls="--", alpha=0.35)

fig.tight_layout()

plot_path = OUT_DIR / "deep_history_equity_curve.png"
fig.savefig(str(plot_path), dpi=150)
plt.close(fig)
print(f"Equity curve saved → {plot_path}")

# ──────────────────────────────────────────────
# 10.  SAVE RESULTS TO DISK
# ──────────────────────────────────────────────

# ── stress_test_signals.csv: Monthly rebalances + circuit-breaker events merged ──
sig_out = signals.copy()
sig_out["allocation"] = signals["allocations"].apply(
    lambda d: " | ".join(f"{k}:{v:.0%}" for k, v in sorted(d.items())))
sig_out["event_type"] = "monthly_rebalance"
cols_to_save = [c for c in sig_out.columns if c not in ("allocations", "prev_holdings")]

# Build CB event rows for signals.csv
if not cb_log.empty:
    cb_out = cb_log.copy()
    cb_out["event_type"] = "circuit_breaker"
    cb_out["allocation"] = cb_out["asset"].apply(lambda a: f"{a}:SOLD → BIL")
    cb_out["n_eligible"] = np.nan
    combined = pd.concat([sig_out[cols_to_save], cb_out], axis=0, sort=True)
    combined = combined.sort_index()
else:
    combined = sig_out[cols_to_save]

sig_path = OUT_DIR / "stress_test_signals.csv"
combined.to_csv(str(sig_path))
print(f"Signal table  saved → {sig_path}  ({len(combined)} events: "
      f"{len(signals)} monthly + {len(cb_log) if not cb_log.empty else 0} CB)")

# ── stress_test_summary.csv: full-period + sub-period metrics ──
summary_full = pd.DataFrame({
    "Asymm_CB_Synth2x_DeepHistory": strat_m,
    "Buy_Hold_SPY_1x":              base_m,
})

# Append sub-period results
sub_df = pd.DataFrame(subperiod_results)

# Combine into one summary file
with open(OUT_DIR / "stress_test_summary.csv", "w") as f:
    f.write("# Deep History Realism Stress Test — Summary\n")
    f.write(f"# Backtest: {BACKTEST_START} to {END_DATE}\n")
    f.write(f"# Dynamic borrow: ^IRX + {SPREAD_OVER_IRX:.2%}\n")
    f.write(f"# Leveraged TER: {LEV_TER_ANNUAL:.4f}, Standard TER: {STD_TER_ANNUAL:.4f}\n")
    f.write(f"# Friction: {TRANSACTION_COST:.4f} per trade\n")
    f.write(f"# CB fires: {total_cb_fires}\n\n")
    f.write("## Full Period Metrics\n")
    summary_full.to_csv(f)
    f.write("\n## Sub-Period Analysis\n")
    sub_df.to_csv(f, index=False)

sum_path = OUT_DIR / "stress_test_summary.csv"
print(f"Perf summary  saved → {sum_path}")

print("\n✓ Deep History Realism Stress Test complete.")
print(f"  Backtest span: {active_days[0].date()} → {active_days[-1].date()} "
      f"({len(active_days)} trading days, {len(signals)} months)")
print(f"  Strategy CAGR: {strat_m['CAGR']:.2%}  |  SPY B&H CAGR: {base_m['CAGR']:.2%}")
print(f"  Strategy MDD:  {strat_m['Max Drawdown']:.2%}  |  SPY B&H MDD: {base_m['Max Drawdown']:.2%}")
print(f"  Strategy SR:   {strat_m['Sharpe Ratio']:.2f}  |  SPY B&H SR: {base_m['Sharpe Ratio']:.2f}")
