"""Download settled KXINX markets and their hourly quotes from Kalshi's public API (no key needed).

Settled markets older than the historical cutoff live under /historical/...; newer ones under the
live endpoints. We try historical first and fall back to live.
"""
import time
import pandas as pd
import requests

from config import KALSHI_BASE, SERIES


def _get(path, params=None, tries=6):
    """GET with backoff on rate limits (429) and dropped connections."""
    for attempt in range(tries):
        try:
            r = requests.get(f"{KALSHI_BASE}{path}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise requests.ConnectionError(f"gave up on {path} after {tries} tries")


def _paged_markets(path, params):
    out, cursor = [], None
    while True:
        p = dict(params, limit=1000, **({"cursor": cursor} if cursor else {}))
        js = _get(path, p)
        out += js.get("markets", [])
        cursor = js.get("cursor")
        if not cursor:
            return out


def fetch_markets():
    """All settled daily S&P-close markets, one row per bracket.

    Filtering by series KXINX also returns older related series. We keep the daily close series only:
    INX (2022-2024) and its successor KXINX (2024 on). Weekly/monthly (INXW, INXM), INXD and one-offs
    are dropped so every event is the same contract type.
    """
    hist = _paged_markets("/historical/markets", {"series_ticker": SERIES})
    live = _paged_markets("/markets", {"series_ticker": SERIES, "status": "settled"})
    for m in hist:
        m["_source"] = "historical"
    for m in live:
        m["_source"] = "live"
    df = pd.DataFrame(hist + live).drop_duplicates("ticker")
    df["prefix"] = df["event_ticker"].str.split("-").str[0]
    df = df[df["prefix"].isin(["INX", "KXINX"])]
    df = df[~df["event_ticker"].str.endswith("B")]            # one-off variants
    # Settlement date from the ticker (e.g. KXINX-26OCT26H1600 -> 2026-10-26); close_time is not always reliable.
    df["settle_date"] = pd.to_datetime(
        df["event_ticker"].str.extract(r"-(\d{2}[A-Z]{3}\d{2})")[0], format="%y%b%d")
    keep = ["ticker", "event_ticker", "strike_type", "floor_strike", "cap_strike",
            "result", "expiration_value", "settle_date", "_source"]
    return df[keep].reset_index(drop=True)


def fetch_candles(ticker, source, start_ts, end_ts):
    """Hourly candles for one market between two Unix timestamps."""
    params = {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": 60}
    if source == "historical":
        path = f"/historical/markets/{ticker}/candlesticks"
    else:
        path = f"/series/{SERIES}/markets/{ticker}/candlesticks"
    try:
        js = _get(path, params)
    except requests.RequestException:
        return None                       # None = failed (retry later); empty frame = no quotes
    rows = []
    for c in js.get("candlesticks", []):
        rows.append({
            "ticker": ticker,
            "end_ts": c["end_period_ts"],
            "yes_bid": _close(c.get("yes_bid")),
            "yes_ask": _close(c.get("yes_ask")),
        })
    return pd.DataFrame(rows)


def _close(side):
    """Closing quote of a candle side. Historical endpoint uses 'close', live uses 'close_dollars'."""
    side = side or {}
    return _num(side.get("close", side.get("close_dollars")))


def _num(x):
    """Kalshi sends dollar strings like '0.5600'; older payloads may send integer cents."""
    if x is None:
        return None
    if isinstance(x, str) and "." in x:
        return float(x)
    return float(x) / 100
