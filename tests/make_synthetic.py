"""Fake S&P + fake Kalshi data with KNOWN volatility, to check the pipeline end to end.
The fake market prices a slightly wrong vol, so a correct model should beat it a little.
Run: python tests/make_synthetic.py && python src/evaluate.py data_synth out_synth
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
OUT = os.path.join(os.path.dirname(__file__), "..", "data_synth")
os.makedirs(OUT, exist_ok=True)

# 1) S&P path with GARCH(1,1) volatility
dates = pd.bdate_range("2018-01-01", "2026-12-18")
n = len(dates)
var = np.empty(n); r = np.empty(n)
var[0] = 0.01 ** 2
for t in range(n):
    if t:
        var[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.90 * var[t - 1]
    r[t] = np.sqrt(var[t]) * rng.standard_normal()
close = 2700 * np.exp(np.cumsum(r))
opn = np.r_[close[0], close[:-1]] * np.exp(0.2 * np.sqrt(var) * rng.standard_normal(n))
hi = np.maximum(opn, close) * np.exp(np.abs(0.5 * np.sqrt(var) * rng.standard_normal(n)))
lo = np.minimum(opn, close) * np.exp(-np.abs(0.5 * np.sqrt(var) * rng.standard_normal(n)))
spx = pd.DataFrame({"Open": opn, "High": hi, "Low": lo, "Close": close}, index=dates)
spx.to_csv(f"{OUT}/spx.csv")

# 2) Kalshi-like events for the last 250 days: 25-point brackets around the prior close
from scipy.stats import norm
mk, cd = [], []
for t in range(n - 250, n):
    day, prev = dates[t], close[t - 1]
    center = round(prev / 25) * 25
    edges = center + 25 * np.arange(-10, 11)
    sig_mkt = np.sqrt(var[t]) * 1.15          # market overprices vol by 15%
    snap = pd.Timestamp(dates[t - 1]).replace(hour=23).tz_localize("America/New_York").timestamp()
    rows = [("less", None, edges[0] - 0.01)] + \
           [("between", edges[i], edges[i + 1] - 0.01) for i in range(len(edges) - 1)] + \
           [("greater", edges[-1], None)]
    for j, (st, f, c) in enumerate(rows):
        lo_ = -np.inf if f is None else np.log(f / prev) / sig_mkt
        hi_ = np.inf if c is None else np.log(c / prev) / sig_mkt
        p = norm.cdf(hi_) - norm.cdf(lo_)
        lo_s = -np.inf if f is None else f
        hi_s = np.inf if c is None else c + 0.01
        y = "yes" if lo_s <= close[t] < hi_s else "no"
        tk = f"KXINX-{day:%y%b%d}-B{j}"
        mk.append({"ticker": tk, "event_ticker": f"KXINX-{day:%y%b%d}", "strike_type": st,
                   "floor_strike": f, "cap_strike": c, "close_time": f"{day:%Y-%m-%d}T21:00:00Z",
                   "result": y, "settle_date": day, "_source": "historical"})
        if p > 0.005:
            bid, ask = max(round(p - 0.01, 2), 0.0), min(round(p + 0.01, 2), 1.0)
            cd.append({"ticker": tk, "end_ts": snap, "yes_bid": bid, "yes_ask": ask})
pd.DataFrame(mk).to_csv(f"{OUT}/markets.csv", index=False)
pd.DataFrame(cd).to_csv(f"{OUT}/candles.csv", index=False)
print("wrote", OUT)
