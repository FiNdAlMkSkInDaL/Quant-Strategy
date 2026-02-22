"""
Trading 212 Paper Trading API Executor
=======================================
Robust, secure wrapper around the Trading 212 Beta REST API (demo/paper).
Implements:
  • Asymmetric Circuit Breaker Baseline logic (daily + monthly).
  • Portfolio reconciliation engine (target weights → delta orders).
  • yfinance-based market data pipeline with SMA, momentum, and veto metrics.
  • DRY_RUN mode for safe testing without live order submission.

Authentication uses HTTP Basic Auth (Base64 of API_KEY:API_SECRET) per the
official docs at https://docs.trading212.com/api

Usage:
    1. Create a `.env` file in the project root with:
           T212_API_KEY=<your_api_key_id>
           T212_API_SECRET=<your_api_secret>
    2. Run:  python t212_paper_executor.py
"""

from __future__ import annotations

import base64
import calendar
import json
import logging
import math
import os
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

# ── Execution Mode Flag ────────────────────────────────────────────
# When True the script calculates everything and logs the exact orders
# it *would* place, but does NOT fire the POST request to T212.
DRY_RUN: bool = False

# ── Logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("T212PaperExecutor")

# ── Constants ───────────────────────────────────────────────────────
BASE_URL = "https://demo.trading212.com"  # Paper/demo environment ONLY
REQUEST_TIMEOUT = 30  # seconds
MAX_RETRIES = 5
RETRY_BACKOFF = 2.0  # exponential backoff multiplier (seconds)

# ── Ticker Mapping: Yahoo Finance → Trading 212 API ────────────────
# TODO: Manually verify the exact T212 instrument strings in the
#       Trading 212 API instrument search before going live. The T212
#       ticker may differ (e.g. "CSP1_EQ" vs "CSP1"). Check via
#       GET /api/v0/equity/metadata/instruments for the canonical names.
YAHOO_TO_T212: dict[str, str] = {
    "CSP1.L": "CSP1",   # iShares Core S&P 500 UCITS ETF (Acc)
    "CNDX.L": "CNDX",   # iShares NASDAQ-100 UCITS ETF (Acc)
    "SGLN.L": "SGLN",   # iShares Physical Gold ETC
    "IBTL.L": "IBTL",   # iShares $ Treasury Bond 20+yr UCITS ETF (Acc)
    "CMOD.L": "CMOD",   # iShares Diversified Commodity Swap UCITS ETF
    "CSH2.L": "CSH2",   # Lyxor Smart Overnight Return UCITS ETF (Cash proxy)
}

# ── GBX → GBP Price Multipliers ────────────────────────────────────
# Yahoo Finance reports most LSE-listed ETFs in GBX (pence sterling).
# Multiply the Yahoo price by this factor to obtain the true GBP price
# that Trading 212 uses for order value calculations.
# Rule of thumb: if the Yahoo price is > ~100 it is almost certainly in GBX.
PRICE_MULTIPLIERS: dict[str, float] = {
    "CSP1.L": 0.01,   # quoted in GBX → ÷100 for GBP
    "CNDX.L": 0.01,   # quoted in GBX → ÷100 for GBP
    "SGLN.L": 1.0,    # quoted in GBP (USD-denominated ETC, GBP price)
    "IBTL.L": 0.01,   # quoted in GBX → ÷100 for GBP
    "CMOD.L": 1.0,    # quoted in GBP
    "CSH2.L": 0.01,   # quoted in GBX → ÷100 for GBP
}

# ── Strategy Universe ───────────────────────────────────────────────
YAHOO_TICKERS: list[str] = list(YAHOO_TO_T212.keys())
CORE_UNIVERSE: list[str] = ["CSP1.L", "CNDX.L", "SGLN.L", "IBTL.L", "CMOD.L"]
CASH_PROXY: str = "CSH2.L"

# ── Strategy Parameters ────────────────────────────────────────────
SMA_WINDOW: int = 100          # 100-day simple moving average
PRIMARY_MOM_DAYS: int = 84     # 4-month return look-back (trading days)
VETO_DAYS: int = 21            # 1-month return look-back (short-term veto)
REENTRY_MULT: float = 1.01    # SMA multiplier for monthly eligibility
RIPCORD_MULT: float = 0.97    # SMA multiplier for daily circuit breaker
TOP_N: int = 2                 # Number of top assets for equal-weight
DATA_HISTORY_DAYS: int = 150   # Trading days of history to download


# ═════════════════════════════════════════════════════════════════════
#  GBX / GBP PRICE NORMALIZATION
# ═════════════════════════════════════════════════════════════════════

def _normalize_uk_series(series: pd.Series) -> tuple[pd.Series, int, bool]:
    """
    Normalize a single UK price series from mixed GBp/GBP to pure GBP.

    Returns (cleaned_series, num_outliers_fixed, was_bulk_converted).
    """
    series = series.copy()

    # ── Step 1: Fix stray rows that are on the wrong scale ──────────
    # Use the series median as the reference price level.  Any day
    # that is 10× above or below the median is clearly on the wrong
    # unit (GBp vs GBP) and gets scaled back.
    median_price = series.median()
    outliers_fixed = 0

    if median_price > 0:
        too_low = series < (median_price * 0.1)
        too_high = series > (median_price * 10.0)

        if too_low.any():
            series.loc[too_low] *= 100.0
            outliers_fixed += int(too_low.sum())
        if too_high.any():
            series.loc[too_high] /= 100.0
            outliers_fixed += int(too_high.sum())

    # ── Step 2: Bulk conversion if the whole series is in pence ─────
    # After fixing individual outliers, recompute the median.
    # If it's still > 1000, the entire series is almost certainly
    # denominated in GBX (pence) and needs to be divided by 100.
    new_median = series.median()
    bulk_converted = False

    if new_median > 1000.0:
        series = series / 100.0
        bulk_converted = True

    return series, outliers_fixed, bulk_converted


def normalize_gbx_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and fix GBP ↔ GBp (pence) mixing in yfinance LSE (.L) data.

    Yahoo Finance sometimes returns a mix of GBP and GBX (pence sterling)
    prices within the same historical series for London Stock Exchange
    tickers.  A genuine price of £72.91 can sit next to a pence-quoted
    row of 7291p, which makes SMA / momentum calculations wildly wrong
    (e.g. SMA100 = 5042 vs price = 72 → bogus −98% 4-month return).

    Algorithm (applied independently to each .L column):
      1. Compute the series median as the reference price level.
      2. Any row < 10% of the median is scaled ×100 (GBP → GBp stray).
         Any row > 10× the median is scaled ÷100 (GBp → GBP stray).
      3. Recompute the median after outlier fixing.  If the new median
         is still > 1000, the *entire* series is in pence — divide
         everything by 100 to convert to GBP.

    Only columns whose name ends with '.L' are processed.  All others
    are returned untouched.

    Parameters
    ----------
    prices : pd.DataFrame
        Close-price DataFrame (rows = dates, cols = tickers).

    Returns
    -------
    pd.DataFrame
        A copy of ``prices`` with all .L columns normalised to GBP.
    """
    cleaned = prices.copy()

    for col in cleaned.columns:
        if not str(col).endswith(".L"):
            continue

        series = cleaned[col].dropna()
        if series.empty:
            continue

        fixed_series, n_outliers, bulk = _normalize_uk_series(series)
        cleaned.loc[fixed_series.index, col] = fixed_series

        if n_outliers > 0 or bulk:
            logger.info(
                "GBX normaliser: %s — %d stray row(s) rescaled%s  "
                "(series length: %d)",
                col,
                n_outliers,
                " + bulk ÷100 (entire series was in pence)" if bulk else "",
                len(series),
            )

    return cleaned


# ═════════════════════════════════════════════════════════════════════
#  ERROR HANDLING
# ═════════════════════════════════════════════════════════════════════

class T212APIError(Exception):
    """Custom exception for Trading 212 API errors."""

    def __init__(self, status_code: int, message: str, response_body: Any = None):
        self.status_code = status_code
        self.message = message
        self.response_body = response_body
        super().__init__(f"HTTP {status_code}: {message}")


# ═════════════════════════════════════════════════════════════════════
#  T212 API WRAPPER
# ═════════════════════════════════════════════════════════════════════

class T212API:
    """
    Secure wrapper for the Trading 212 Paper Trading (demo) REST API.

    Authentication uses HTTP Basic Auth per the official T212 docs:
        Authorization: Basic base64(API_KEY:API_SECRET)

    Credentials are loaded from environment variables T212_API_KEY and
    T212_API_SECRET (typically set via a .env file that is **never**
    committed to version control).
    """

    def __init__(self) -> None:
        # Load .env from the same directory as this script
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        load_dotenv(dotenv_path=env_path)

        api_key = os.environ.get("T212_API_KEY")
        api_secret = os.environ.get("T212_API_SECRET")

        if not api_key or not api_secret:
            logger.critical(
                "T212_API_KEY and/or T212_API_SECRET not found in environment. "
                "Create a .env file with both values."
            )
            raise EnvironmentError(
                "Missing T212_API_KEY / T212_API_SECRET environment variables."
            )

        # Build HTTP Basic Auth header: Base64(api_key:api_secret)
        credentials = f"{api_key}:{api_secret}"
        encoded = base64.b64encode(credentials.encode("utf-8")).decode("utf-8")

        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Basic {encoded}"})
        logger.info("T212API initialised (base_url=%s)", BASE_URL)

    # ── Private helpers ─────────────────────────────────────────────

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict | None = None,
        payload: dict | None = None,
    ) -> Any:
        """
        Central HTTP dispatcher with retry logic, logging, and error handling.

        Returns the parsed JSON body on success.
        Raises T212APIError on non-2xx responses after all retries are exhausted.
        """
        url = f"{BASE_URL}{endpoint}"
        last_exc: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                logger.debug(
                    "→ %s %s  (attempt %d/%d)  params=%s  payload=%s",
                    method.upper(),
                    endpoint,
                    attempt,
                    MAX_RETRIES,
                    params,
                    payload,
                )

                resp = self._session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

                logger.debug(
                    "← %d %s  (%d bytes)",
                    resp.status_code,
                    resp.reason,
                    len(resp.content),
                )

                # ── Success ─────────────────────────────────────────
                if resp.ok:
                    try:
                        body = resp.json()
                    except ValueError:
                        body = resp.text
                    logger.info(
                        "✓ %s %s → %d",
                        method.upper(),
                        endpoint,
                        resp.status_code,
                    )
                    return body

                # ── Rate-limit (429) — back off and retry ───────────
                if resp.status_code == 429:
                    wait = RETRY_BACKOFF ** attempt
                    logger.warning(
                        "Rate-limited (429) on %s %s — retrying in %.1fs …",
                        method.upper(),
                        endpoint,
                        wait,
                    )
                    time.sleep(wait)
                    continue

                # ── Client / server errors ──────────────────────────
                try:
                    error_body = resp.json()
                except ValueError:
                    error_body = resp.text

                logger.error(
                    "✗ %s %s → HTTP %d  body=%s",
                    method.upper(),
                    endpoint,
                    resp.status_code,
                    json.dumps(error_body) if isinstance(error_body, dict) else error_body,
                )

                # Don't retry 4xx (except 429 handled above)
                if 400 <= resp.status_code < 500:
                    raise T212APIError(resp.status_code, resp.reason, error_body)

                # 5xx — retry
                last_exc = T212APIError(resp.status_code, resp.reason, error_body)

            except requests.exceptions.ConnectionError as exc:
                logger.warning(
                    "Connection error on attempt %d/%d for %s %s: %s",
                    attempt,
                    MAX_RETRIES,
                    method.upper(),
                    endpoint,
                    exc,
                )
                last_exc = exc

            except T212APIError:
                raise  # already logged — propagate immediately

            except requests.exceptions.RequestException as exc:
                logger.error("Unexpected request error: %s", exc)
                last_exc = exc

            # Back off before next retry
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF ** attempt
                logger.info("Retrying in %.1fs …", wait)
                time.sleep(wait)

        # All retries exhausted
        if isinstance(last_exc, T212APIError):
            raise last_exc
        raise T212APIError(
            status_code=0,
            message=f"Request failed after {MAX_RETRIES} retries: {last_exc}",
        )

    # ── Public API methods ──────────────────────────────────────────

    def get_account_info(self) -> dict[str, Any]:
        """GET /api/v0/equity/account/info"""
        logger.info("Fetching account info …")
        data = self._request("GET", "/api/v0/equity/account/info")
        logger.info("Account info → %s", data)
        return data

    def get_account_cash(self) -> dict[str, Any]:
        """
        GET /api/v0/equity/account/cash

        Returns the paper account's cash balances:
            free, total, ppl, result, invested, pipiResult, blocked
        """
        logger.info("Fetching account cash …")
        data = self._request("GET", "/api/v0/equity/account/cash")
        logger.info(
            "Cash  →  free=%.2f  total=%.2f  invested=%.2f  ppl=%.2f",
            data.get("free", 0),
            data.get("total", 0),
            data.get("invested", 0),
            data.get("ppl", 0),
        )
        return data

    def get_open_positions(self) -> list[dict[str, Any]]:
        """
        GET /api/v0/equity/portfolio

        Returns a list of all open equity positions in the paper account.
        Each position dict typically includes:
            ticker, quantity, averagePrice, currentPrice, ppl, fxPpl, etc.
        """
        logger.info("Fetching open positions …")
        positions = self._request("GET", "/api/v0/equity/portfolio")

        if not positions:
            logger.info("No open positions.")
            return []

        # The endpoint may return a list or a single dict; normalise
        if isinstance(positions, dict):
            positions = [positions]

        logger.info("Open positions (%d):", len(positions))
        for pos in positions:
            logger.info(
                "  %-12s  qty=%-8s  avgPrice=%-10s  ppl=%-10s",
                pos.get("ticker", "???"),
                pos.get("quantity", "?"),
                pos.get("averagePrice", "?"),
                pos.get("ppl", "?"),
            )
        return positions

    def get_position(self, ticker: str) -> dict[str, Any]:
        """GET /api/v0/equity/portfolio/{ticker}"""
        logger.info("Fetching position for %s …", ticker)
        return self._request("GET", f"/api/v0/equity/portfolio/{ticker}")

    def place_market_order(
        self,
        ticker: str,
        quantity: float,
        action: str,
    ) -> dict[str, Any]:
        """
        POST /api/v0/equity/orders/market

        Places a market order on the paper account.

        Parameters
        ----------
        ticker   : str   – The T212 instrument ticker (e.g. "CSP1").
        quantity : float – Number of shares/units (always positive).
        action   : str   – "BUY" or "SELL" (case-insensitive).
        """
        action = action.strip().upper()
        if action not in ("BUY", "SELL"):
            raise ValueError(f"action must be 'BUY' or 'SELL', got '{action}'")

        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")

        # T212 Beta API rejects quantities with excessive decimal places.
        # Enforce a maximum of 4 decimal places as a safety net.
        quantity = round(quantity, 4)

        # T212 market-order API: positive qty = buy, negative qty = sell
        signed_qty = quantity if action == "BUY" else -quantity

        payload = {
            "ticker": ticker,
            "quantity": signed_qty,
            "timeValidity": "DAY",
        }

        logger.info(
            "Placing MARKET %s  ticker=%s  qty=%.4f  (signed=%.4f) …",
            action,
            ticker,
            quantity,
            signed_qty,
        )

        endpoint = "/api/v0/equity/orders/market"
        url = f"{BASE_URL}{endpoint}"

        try:
            resp = self._session.post(
                url,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )

            if resp.status_code == 200:
                result = resp.json()
                order_id = result.get("id", "N/A")
                logger.info(
                    "SUCCESS: %s %.4f of %s. Order ID: %s",
                    action, quantity, ticker, order_id,
                )
                return result
            else:
                logger.critical(
                    "CRITICAL: Order FAILED for %s %s %.4f — "
                    "HTTP %d — Response: %s",
                    action, ticker, quantity,
                    resp.status_code, resp.text,
                )
                raise T212APIError(resp.status_code, resp.reason, resp.text)

        except requests.exceptions.RequestException as exc:
            logger.critical(
                "CRITICAL: Network error placing order %s %s %.4f — %s",
                action, ticker, quantity, exc,
            )
            raise

    def get_total_account_value(self) -> float:
        """
        Returns the total account value = Cash (total) + Portfolio invested value.

        Uses the `total` field from /account/cash which T212 defines as
        the sum of free cash + currently invested capital + unrealised P&L.
        """
        cash_data = self.get_account_cash()
        total_value = float(cash_data.get("total", 0.0))
        logger.info("Total account value = £%.2f", total_value)
        return total_value


# ═════════════════════════════════════════════════════════════════════
#  MARKET DATA ENGINE  (yfinance)
# ═════════════════════════════════════════════════════════════════════

class MarketDataEngine:
    """
    Downloads market data via yfinance and computes all strategy metrics:
      • 100-day SMA
      • 4-month (84 day) return
      • 4-month annualised volatility
      • Momentum_Score = 4m Return / 4m Volatility
      • 1-month (21 day) return  (Short_Term_Veto)
    """

    def __init__(self, tickers: list[str], history_days: int = DATA_HISTORY_DAYS):
        self.tickers = tickers
        self.history_days = history_days
        self.prices: pd.DataFrame | None = None
        self.sma_100: pd.DataFrame | None = None
        self.return_4m: pd.DataFrame | None = None
        self.vol_4m: pd.DataFrame | None = None
        self.momentum_score: pd.DataFrame | None = None
        self.return_1m: pd.DataFrame | None = None

    def fetch_market_data(self) -> pd.DataFrame:
        """
        Downloads the last ~150 trading days of daily close prices for all
        .L tickers via yfinance.  Computes all derived metrics.

        Returns the close-price DataFrame (rows = dates, cols = tickers).
        """
        # Calendar days to cover at least `history_days` trading days
        # (rough ratio: ~252 trading days / 365 calendar days ≈ 0.69)
        cal_days = int(self.history_days / 0.69) + 30  # generous buffer
        start_date = (datetime.now() - timedelta(days=cal_days)).strftime("%Y-%m-%d")
        end_date = datetime.now().strftime("%Y-%m-%d")

        logger.info(
            "Downloading %d tickers from %s to %s via yfinance …",
            len(self.tickers),
            start_date,
            end_date,
        )

        raw = yf.download(
            self.tickers,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
        )

        # yf.download returns a MultiIndex DataFrame when multiple tickers
        # are requested:  columns = (Price, Ticker).  Extract 'Close'.
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:
            # Single ticker returns flat columns
            prices = raw[["Close"]].rename(columns={"Close": self.tickers[0]})

        prices = prices[self.tickers].dropna(how="all").ffill().dropna()
        logger.info(
            "Price matrix: %d days × %d tickers  (%s → %s)",
            len(prices),
            len(prices.columns),
            prices.index[0].strftime("%Y-%m-%d"),
            prices.index[-1].strftime("%Y-%m-%d"),
        )

        # ── GBX / GBP normalisation ────────────────────────────────
        # yfinance sometimes mixes pence (GBX) and pounds (GBP) within
        # the same historical series for .L tickers.  Fix that *before*
        # computing any rolling metrics so SMAs and returns are correct.
        prices = normalize_gbx_prices(prices)
        logger.info("GBX→GBP normalisation pass complete ✓")

        self.prices = prices

        # ── Derived metrics ─────────────────────────────────────────
        daily_ret = prices.pct_change()

        # 100-day SMA
        self.sma_100 = prices.rolling(SMA_WINDOW).mean()

        # 4-month (84-day) return
        self.return_4m = prices / prices.shift(PRIMARY_MOM_DAYS) - 1.0

        # 4-month (84-day) annualised volatility
        self.vol_4m = daily_ret.rolling(PRIMARY_MOM_DAYS).std() * np.sqrt(252)

        # Momentum Score = 4m Return / 4m Volatility
        self.momentum_score = (self.return_4m / self.vol_4m).replace(
            [np.inf, -np.inf], 0.0
        ).fillna(0.0)

        # 1-month (21-day) return — Short-Term Veto
        self.return_1m = prices / prices.shift(VETO_DAYS) - 1.0

        logger.info("All strategy metrics computed ✓")
        return prices

    def get_latest_metrics(self) -> dict[str, dict[str, float]]:
        """
        Returns a dictionary keyed by ticker with the latest computed metrics:
            {ticker: {price, sma_100, return_4m, vol_4m, momentum_score, return_1m}}
        """
        if self.prices is None:
            raise RuntimeError("Call fetch_market_data() first.")

        result: dict[str, dict[str, float]] = {}
        for tkr in self.tickers:
            result[tkr] = {
                "price": float(self.prices[tkr].iloc[-1]),
                "sma_100": float(self.sma_100[tkr].iloc[-1])
                    if not pd.isna(self.sma_100[tkr].iloc[-1]) else np.nan,
                "return_4m": float(self.return_4m[tkr].iloc[-1])
                    if not pd.isna(self.return_4m[tkr].iloc[-1]) else np.nan,
                "vol_4m": float(self.vol_4m[tkr].iloc[-1])
                    if not pd.isna(self.vol_4m[tkr].iloc[-1]) else np.nan,
                "momentum_score": float(self.momentum_score[tkr].iloc[-1])
                    if not pd.isna(self.momentum_score[tkr].iloc[-1]) else 0.0,
                "return_1m": float(self.return_1m[tkr].iloc[-1])
                    if not pd.isna(self.return_1m[tkr].iloc[-1]) else np.nan,
            }
        return result


# ═════════════════════════════════════════════════════════════════════
#  DATE UTILITIES
# ═════════════════════════════════════════════════════════════════════

def get_last_trading_day_of_month(year: int, month: int) -> date:
    """
    Returns the last *trading* day of the given calendar month using only
    the ``datetime`` and ``calendar`` modules — no reliance on yfinance
    trading calendars.

    Algorithm:
      1. Find the absolute last calendar day of the month.
      2. If it falls on Saturday, roll back to Friday.
         If it falls on Sunday, roll back to Friday.
      3. (Bank holidays are NOT handled — acceptable for a daily script
         that will simply run the circuit breaker on the actual last
         trading day instead.)
    """
    last_day_num = calendar.monthrange(year, month)[1]
    last_date = date(year, month, last_day_num)

    # Roll back weekends to the preceding Friday
    weekday = last_date.weekday()  # Mon=0 … Sun=6
    if weekday == 5:        # Saturday → Friday
        last_date -= timedelta(days=1)
    elif weekday == 6:      # Sunday → Friday
        last_date -= timedelta(days=2)

    return last_date


def is_last_trading_day_of_month(check_date: date, trading_dates: pd.DatetimeIndex | None = None) -> bool:
    """
    Returns True if ``check_date`` is the last trading day of its month.

    Uses a strict calendar calculation (weekends rolled to preceding
    Friday) rather than relying on the last index of a yfinance
    DataFrame.  The ``trading_dates`` parameter is accepted for
    backward-compatibility but is **not** used.
    """
    true_last = get_last_trading_day_of_month(check_date.year, check_date.month)
    return check_date == true_last


# ═════════════════════════════════════════════════════════════════════
#  LOGIC ENGINE
# ═════════════════════════════════════════════════════════════════════

def calculate_target_allocations(
    current_date: date,
    market_data: MarketDataEngine,
    api: T212API,
) -> dict[str, float] | None:
    """
    Core allocation logic implementing the Asymmetric Circuit Breaker
    Baseline strategy.

    Parameters
    ----------
    current_date : date
        The date to evaluate (typically today).
    market_data : MarketDataEngine
        Pre-loaded market data with all metrics computed.
    api : T212API
        Live API handle to query current positions (for circuit breaker).

    Returns
    -------
    dict[str, float] | None
        Target weight dictionary (e.g. {'CSP1.L': 0.5, 'CNDX.L': 0.5}),
        or None if no action is needed today (non-month-end day with no
        circuit breaker firing).
    """
    if market_data.prices is None:
        raise RuntimeError("Market data not loaded. Call fetch_market_data() first.")

    metrics = market_data.get_latest_metrics()

    last_day = is_last_trading_day_of_month(current_date)
    true_last = get_last_trading_day_of_month(current_date.year, current_date.month)
    logger.info(
        "Calendar check: today=%s  last_trading_day_of_month=%s  is_last=%s",
        current_date, true_last, last_day,
    )

    # ────────────────────────────────────────────────────────────────
    #  LAST TRADING DAY OF MONTH  →  Full Monthly Rebalance
    # ────────────────────────────────────────────────────────────────
    if last_day:
        logger.info("═" * 60)
        logger.info("MONTHLY REBALANCE — Last trading day of %s-%02d",
                     current_date.year, current_date.month)
        logger.info("═" * 60)

        # Eligibility: Price > SMA100 * 1.01  AND  1-month Return > 0
        eligible: list[tuple[str, float]] = []
        for tkr in CORE_UNIVERSE:
            m = metrics[tkr]
            sma = m["sma_100"]
            price = m["price"]
            ret_1m = m["return_1m"]
            mom = m["momentum_score"]

            if pd.isna(sma) or pd.isna(ret_1m):
                logger.info("  %s: SKIP (insufficient data)", tkr)
                continue

            above_sma = price > (sma * REENTRY_MULT)
            positive_veto = ret_1m > 0.0

            logger.info(
                "  %s: price=%.4f  SMA100=%.4f  threshold=%.4f  "
                "above=%s | ret_1m=%.4f  veto_pass=%s | mom_score=%.4f",
                tkr, price, sma, sma * REENTRY_MULT,
                above_sma, ret_1m, positive_veto, mom,
            )

            if above_sma and positive_veto:
                eligible.append((tkr, mom))

        # Rank by Momentum_Score descending
        eligible.sort(key=lambda x: x[1], reverse=True)
        logger.info("Eligible assets (%d): %s",
                     len(eligible), [e[0] for e in eligible])

        # Allocate
        target_weights: dict[str, float] = {}

        if len(eligible) >= TOP_N:
            # Top-N equal weight (50/50 for N=2)
            weight = 1.0 / TOP_N
            for tkr, _ in eligible[:TOP_N]:
                target_weights[tkr] = weight
            logger.info("Allocation: Top-%d equal weight → %s", TOP_N, target_weights)

        elif len(eligible) == 1:
            # 1 eligible → 50% asset, 50% cash
            target_weights[eligible[0][0]] = 0.5
            target_weights[CASH_PROXY] = 0.5
            logger.info("Allocation: 1 eligible → 50/50 with cash → %s", target_weights)

        else:
            # 0 eligible → 100% cash
            target_weights[CASH_PROXY] = 1.0
            logger.info("Allocation: 0 eligible → 100%% cash")

        return target_weights

    # ────────────────────────────────────────────────────────────────
    #  ANY OTHER DAY  →  Daily Circuit Breaker Check
    # ────────────────────────────────────────────────────────────────
    else:
        logger.info("─" * 60)
        logger.info("DAILY CIRCUIT BREAKER CHECK — %s", current_date)
        logger.info("─" * 60)

        # Retrieve currently held positions from T212
        positions = api.get_open_positions()

        # Build a map of T212 ticker → Yahoo ticker for reverse lookup
        t212_to_yahoo = {v: k for k, v in YAHOO_TO_T212.items()}

        # Determine currently held Yahoo tickers and their approximate weights
        # We derive weights from (quantity × currentPrice) / totalAccountValue
        total_value = api.get_total_account_value()
        if total_value <= 0:
            logger.warning("Account value is zero or negative. Skipping circuit breaker.")
            return None

        held_weights: dict[str, float] = {}
        for pos in positions:
            t212_tkr = pos.get("ticker", "")
            yahoo_tkr = t212_to_yahoo.get(t212_tkr)
            if yahoo_tkr is None:
                logger.warning("  Unknown T212 ticker in portfolio: %s — skipping", t212_tkr)
                continue
            qty = float(pos.get("quantity", 0))
            cur_price = float(pos.get("currentPrice", 0))
            position_value = qty * cur_price
            held_weights[yahoo_tkr] = position_value / total_value

        logger.info("Current held weights: %s",
                     {k: f"{v:.4f}" for k, v in held_weights.items()})

        # Check each held core asset against its SMA100 circuit-breaker level
        breaker_fired = False
        updated_weights: dict[str, float] = dict(held_weights)
        cash_addition = 0.0

        for yahoo_tkr, weight in held_weights.items():
            if yahoo_tkr == CASH_PROXY:
                continue  # never circuit-break cash
            if yahoo_tkr not in metrics:
                continue

            m = metrics[yahoo_tkr]
            price = m["price"]
            sma = m["sma_100"]

            if pd.isna(sma):
                logger.info("  %s: SMA not available — skipping CB check", yahoo_tkr)
                continue

            cb_threshold = sma * RIPCORD_MULT

            logger.info(
                "  %s: price=%.4f  SMA100=%.4f  CB_threshold=%.4f  "
                "below=%s  weight=%.4f",
                yahoo_tkr, price, sma, cb_threshold,
                price < cb_threshold, weight,
            )

            if price < cb_threshold:
                logger.warning(
                    "  ⚡ CIRCUIT BREAKER TRIGGERED on %s  "
                    "(price %.4f < SMA100*0.97 = %.4f)",
                    yahoo_tkr, price, cb_threshold,
                )
                breaker_fired = True
                cash_addition += weight
                updated_weights[yahoo_tkr] = 0.0

        if breaker_fired:
            # Allocate freed weight entirely to cash
            current_cash = updated_weights.get(CASH_PROXY, 0.0)
            updated_weights[CASH_PROXY] = current_cash + cash_addition

            # Clean up zero-weight entries
            updated_weights = {k: v for k, v in updated_weights.items() if v > 0.0}

            logger.info("Updated target weights after CB: %s",
                         {k: f"{v:.4f}" for k, v in updated_weights.items()})
            return updated_weights

        # No circuit breaker fired — do nothing
        logger.info("No circuit breaker triggered. No action today.")
        return None


# ═════════════════════════════════════════════════════════════════════
#  EXECUTION ENGINE  (Portfolio Reconciliation)
# ═════════════════════════════════════════════════════════════════════

def rebalance_portfolio(
    target_weights: dict[str, float],
    api: T212API,
    market_data: MarketDataEngine,
) -> None:
    """
    Reconciles the live portfolio to match the target weight allocation.

    Steps:
      1. Get total account value (Cash + Portfolio).
      2. Compute target monetary value per asset.
      3. Compute current monetary value per asset from live positions.
      4. Delta = Target Value − Current Value.
      5. Convert delta to share quantity (delta / current price).
      6. Execute SELL orders first (to free up cash), then BUY orders.
      7. Respects DRY_RUN flag — logs but does not fire if True.

    Parameters
    ----------
    target_weights : dict[str, float]
        Yahoo ticker → target weight (0.0 to 1.0). Must sum to ~1.0.
    api : T212API
        Authenticated API handle.
    market_data : MarketDataEngine
        Market data with latest prices loaded.
    """
    logger.info("=" * 60)
    logger.info("EXECUTION ENGINE — Portfolio Rebalance")
    logger.info("=" * 60)

    weight_sum = sum(target_weights.values())
    if abs(weight_sum - 1.0) > 0.02:
        logger.warning(
            "Target weights sum to %.4f (expected ~1.0). Proceeding anyway.", weight_sum
        )

    # ── Step 1: Total Account Value ─────────────────────────────────
    total_value = api.get_total_account_value()
    if total_value <= 0:
        logger.error("Account value is £%.2f — cannot rebalance.", total_value)
        return

    logger.info("Total account value: £%.2f", total_value)

    # ── Step 2: Target monetary values ──────────────────────────────
    target_values: dict[str, float] = {}
    for yahoo_tkr, weight in target_weights.items():
        target_values[yahoo_tkr] = total_value * weight
    logger.info("Target monetary values: %s",
                 {k: f"£{v:,.2f}" for k, v in target_values.items()})

    # ── Step 3: Current monetary values from live positions ─────────
    positions = api.get_open_positions()
    t212_to_yahoo = {v: k for k, v in YAHOO_TO_T212.items()}

    current_values: dict[str, float] = {}
    current_quantities: dict[str, float] = {}
    current_prices_live: dict[str, float] = {}

    for pos in positions:
        t212_tkr = pos.get("ticker", "")
        yahoo_tkr = t212_to_yahoo.get(t212_tkr)
        if yahoo_tkr is None:
            logger.warning("Unknown T212 ticker %s in portfolio — ignoring", t212_tkr)
            continue

        qty = float(pos.get("quantity", 0))
        cur_price = float(pos.get("currentPrice", 0))
        current_values[yahoo_tkr] = qty * cur_price
        current_quantities[yahoo_tkr] = qty
        current_prices_live[yahoo_tkr] = cur_price

    # For assets not currently held, current value = 0
    all_tickers = set(target_weights.keys()) | set(current_values.keys())

    # ── Step 4: Compute deltas ──────────────────────────────────────
    metrics = market_data.get_latest_metrics()
    orders: list[dict[str, Any]] = []

    for yahoo_tkr in all_tickers:
        target_val = target_values.get(yahoo_tkr, 0.0)
        current_val = current_values.get(yahoo_tkr, 0.0)
        delta_val = target_val - current_val

        # Get price — prefer live T212 price, fall back to yfinance
        if yahoo_tkr in current_prices_live and current_prices_live[yahoo_tkr] > 0:
            price = current_prices_live[yahoo_tkr]
        elif yahoo_tkr in metrics:
            price = metrics[yahoo_tkr]["price"]
        else:
            logger.error("No price available for %s — skipping", yahoo_tkr)
            continue

        if price <= 0:
            logger.error("Invalid price (%.4f) for %s — skipping", price, yahoo_tkr)
            continue

        # ── Step 5: Convert monetary delta → share quantity ─────────
        # Apply GBX→GBP multiplier: Yahoo prices for most LSE ETFs are
        # in pence (GBX).  Multiply by the ticker's PRICE_MULTIPLIER to
        # get the true GBP price before dividing.
        gbp_price = price * PRICE_MULTIPLIERS.get(yahoo_tkr, 1.0)
        delta_shares = delta_val / gbp_price

        # Skip negligible orders (< 0.5% of total value or < 0.001 shares)
        if abs(delta_val) < total_value * 0.005 or abs(delta_shares) < 0.001:
            logger.info(
                "  %s: delta=£%.2f (%.4f shares) — SKIP (below threshold)",
                yahoo_tkr, delta_val, delta_shares,
            )
            continue

        t212_tkr = YAHOO_TO_T212.get(yahoo_tkr)
        if t212_tkr is None:
            logger.error("No T212 mapping for %s — cannot place order", yahoo_tkr)
            continue

        action = "BUY" if delta_shares > 0 else "SELL"
        abs_shares = abs(delta_shares)

        # Round to 4 decimal places (T212 supports fractional shares)
        abs_shares = round(abs_shares, 4)

        orders.append({
            "yahoo_tkr": yahoo_tkr,
            "t212_tkr": t212_tkr,
            "action": action,
            "quantity": abs_shares,
            "delta_value": delta_val,
            "price": price,
            "gbp_price": gbp_price,
        })

        logger.info(
            "  %s (%s): target=£%.2f  current=£%.2f  delta=£%.2f  "
            "→ %s %.4f shares @ yahoo=%.4f  gbp=£%.4f  (mult=%.2f)",
            yahoo_tkr, t212_tkr, target_val, current_val, delta_val,
            action, abs_shares, price, gbp_price,
            PRICE_MULTIPLIERS.get(yahoo_tkr, 1.0),
        )

    if not orders:
        logger.info("No orders to place — portfolio already aligned.")
        return

    # ── Step 6: Order Routing — SELLs first, then BUYs ─────────────
    sell_orders = [o for o in orders if o["action"] == "SELL"]
    buy_orders = [o for o in orders if o["action"] == "BUY"]

    logger.info("Order queue: %d SELLs, %d BUYs", len(sell_orders), len(buy_orders))

    for phase_label, phase_orders in [("SELL", sell_orders), ("BUY", buy_orders)]:
        for order in phase_orders:
            logger.info(
                "  [%s] %s %s  qty=%.4f  (≈ £%.2f)",
                "DRY-RUN" if DRY_RUN else "LIVE",
                order["action"],
                order["t212_tkr"],
                order["quantity"],
                abs(order["delta_value"]),
            )

            if DRY_RUN:
                logger.info(
                    "    → DRY RUN: would %s %.4f of %s — order NOT sent.",
                    order["action"],
                    order["quantity"],
                    order["t212_tkr"],
                )
            else:
                try:
                    result = api.place_market_order(
                        ticker=order["t212_tkr"],
                        quantity=order["quantity"],
                        action=order["action"],
                    )
                    logger.info("    → Order confirmed: %s", result)
                except Exception as exc:
                    logger.critical(
                        "    ✗ Order FAILED for %s %s %.4f of %s — %s\n%s",
                        order["action"],
                        order["t212_tkr"],
                        order["quantity"],
                        order["yahoo_tkr"],
                        exc,
                        traceback.format_exc(),
                    )
                # Polite delay between live orders
                time.sleep(0.5)

    logger.info("Rebalance complete (%s mode).", "DRY-RUN" if DRY_RUN else "LIVE")


# ═════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Full pipeline:
      1. Initialise T212 API connection.
      2. Fetch market data & compute metrics (yfinance).
      3. Determine target allocations (monthly rebalance or circuit breaker).
      4. Reconcile portfolio & execute orders (or log in DRY_RUN mode).
    """
    print("=" * 70)
    print("  Trading 212 — Paper Trading Executor")
    print("  Asymmetric Circuit Breaker Baseline")
    print(f"  Mode: {'DRY RUN (no live orders)' if DRY_RUN else '⚡ LIVE EXECUTION ⚡'}")
    print("=" * 70)
    print()

    today = date.today()
    logger.info("Run date: %s", today)

    # ── Weekend guard ────────────────────────────────────────────────
    # LSE is closed on weekends. Market orders with timeValidity=DAY
    # will be rejected, and circuit-breaker logic on stale Friday prices
    # is meaningless. Exit cleanly rather than fire bad orders.
    if today.weekday() >= 5:  # 5=Saturday, 6=Sunday
        day_name = today.strftime("%A")
        logger.info("Today is %s (%s) — markets are closed. Exiting.", day_name, today)
        print(f"  Today is {day_name} — markets are closed. No action.")
        print("=" * 70)
        return

    # ── 1. API Connection ───────────────────────────────────────────
    try:
        api = T212API()
    except EnvironmentError:
        sys.exit(1)

    # ── Account summary ─────────────────────────────────────────────
    print("─" * 50)
    print("  ACCOUNT SUMMARY")
    print("─" * 50)
    try:
        info = api.get_account_info()
        print(f"  Account ID  : {info.get('id', '?')}")
        print(f"  Currency    : {info.get('currencyCode', '?')}")
    except T212APIError as exc:
        print(f"  ⚠  Account info: {exc}")

    try:
        cash = api.get_account_cash()
        print(f"  Free Cash   : £{cash.get('free', 0):>12,.2f}")
        print(f"  Invested    : £{cash.get('invested', 0):>12,.2f}")
        print(f"  Total Value : £{cash.get('total', 0):>12,.2f}")
    except T212APIError as exc:
        print(f"  ⚠  Cash info: {exc}")

    try:
        positions = api.get_open_positions()
        if positions:
            print(f"\n  Open positions ({len(positions)}):")
            for pos in positions:
                print(
                    f"    {pos.get('ticker', '???'):<10}"
                    f"  qty={pos.get('quantity', 0):>10.4f}"
                    f"  price={pos.get('currentPrice', 0):>10.2f}"
                    f"  P&L={pos.get('ppl', 0):>10.2f}"
                )
        else:
            print("  No open positions.")
    except T212APIError as exc:
        print(f"  ⚠  Positions: {exc}")
    print()

    # ── 2. Market Data ──────────────────────────────────────────────
    print("─" * 50)
    print("  MARKET DATA")
    print("─" * 50)
    mkt = MarketDataEngine(tickers=YAHOO_TICKERS)
    mkt.fetch_market_data()

    # Display latest metrics
    metrics = mkt.get_latest_metrics()
    print(f"\n  {'Ticker':<10} {'Price':>10} {'SMA100':>10} {'Ret4m':>10} "
          f"{'Vol4m':>10} {'MomScore':>10} {'Ret1m':>10}")
    print("  " + "-" * 72)
    for tkr in YAHOO_TICKERS:
        m = metrics[tkr]
        print(
            f"  {tkr:<10} {m['price']:>10.4f} "
            f"{m['sma_100']:>10.4f} "
            f"{m['return_4m']:>10.4f} "
            f"{m['vol_4m']:>10.4f} "
            f"{m['momentum_score']:>10.4f} "
            f"{m['return_1m']:>10.4f}"
        )
    print()

    # ── 3. Target Allocation ────────────────────────────────────────
    print("─" * 50)
    print("  ALLOCATION LOGIC")
    print("─" * 50)
    target_weights = calculate_target_allocations(today, mkt, api)

    if target_weights is None:
        print("  → No action required today (no circuit breaker, not month-end).")
        print()
        print("=" * 70)
        print("  Done.")
        print("=" * 70)
        return

    print(f"\n  Target weights:")
    for tkr, w in target_weights.items():
        print(f"    {tkr:<10}  {w:>6.1%}")
    print()

    # ── 4. Execution ────────────────────────────────────────────────
    print("─" * 50)
    print("  EXECUTION")
    print("─" * 50)
    rebalance_portfolio(target_weights, api, mkt)

    print()
    print("=" * 70)
    print("  Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()
