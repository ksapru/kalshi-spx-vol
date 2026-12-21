"""Extension: when does Kalshi's price become informative?

Scores Kalshi's midpoint at several times between the night before and the close, against the
HAR forecast made at the prior close (which uses no intraday information).
Run: python src/snapshots.py   (after fetch.py; downloads ~20k more candle requests, ~20 min)
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import kalshi
from config import EPS

HERE = os.path.dirname(__file__)
DATA, OUT = f"{HERE}/../data", f"{HERE}/../out"

# (label, day offset from settlement day, hour ET). Offset -1 = prior trading day.
SNAPSHOTS = [("11 PM prior", -1, 23), ("6 AM", 0, 6), ("9 AM", 0, 9),
             ("10 AM", 0, 10), ("12 PM", 0, 12), ("3 PM", 0, 15)]


def ts(day, hour):
    return pd.Timestamp(day).replace(hour=hour).tz_localize("America/New_York").timestamp()


def fetch_day_candles(spx_dates, markets):
    """Hourly candles from 10 PM the prior trading day to 4 PM on the settlement day."""
    parts = f"{DATA}/day_candle_parts"
    os.makedirs(parts, exist_ok=True)

    def one(m):
        prior = spx_dates[spx_dates < m["settle_date"]][-1]
        return kalshi.fetch_candles(m["ticker"], m["_source"], ts(prior, 22), ts(m["settle_date"], 16))

    rows = [m for _, m in markets.iterrows()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), 1000):
            part = f"{parts}/{start:06d}.csv"
            if os.path.exists(part):
                continue
            got = list(pool.map(one, rows[start:start + 1000]))
            ok = [c for c in got if c is not None and len(c)]
            (pd.concat(ok) if ok else pd.DataFrame()).to_csv(part, index=False)
            print(f"  day candles {start + len(ok)}/{len(rows)}", flush=True)
    frames = [pd.read_csv(f"{parts}/{f}") for f in sorted(os.listdir(parts))
              if os.path.getsize(f"{parts}/{f}") > 1]
    return pd.concat(frames)


def kalshi_probs_at(candles, ev, snap):
    """Rescaled midpoints and the raw midpoint sum (book width) at a snapshot."""
    c = candles[candles["ticker"].isin(ev["ticker"]) & (candles["end_ts"] <= snap)]
    last = c.dropna(subset=["yes_bid", "yes_ask"]).sort_values("end_ts").groupby("ticker").last()
    q = last.reindex(ev["ticker"])
    mid = ((q["yes_bid"] + q["yes_ask"]) / 2).fillna(0).values
    if mid.sum() == 0:
        return None, np.nan
    return mid / mid.sum(), mid.sum()


def main():
    spx = pd.read_csv(f"{DATA}/spx.csv", index_col=0, parse_dates=True)
    markets = pd.read_csv(f"{DATA}/markets.csv", parse_dates=["settle_date"])
    markets = markets[markets["settle_date"].isin(spx.index)]
    path = f"{DATA}/day_candles.csv"
    if os.path.exists(path):
        candles = pd.read_csv(path)
    else:
        candles = fetch_day_candles(spx.index.values, markets)
        candles.to_csv(path, index=False)
    # This download starts at 10 PM, so it misses older quotes on markets that opened days earlier.
    # Add the main run's candles (30 hours before 11 PM) so the 11 PM snapshot sees the same quotes.
    candles = pd.concat([pd.read_csv(f"{DATA}/candles.csv"), candles]).drop_duplicates(["ticker", "end_ts"])

    # HAR probabilities from the main run (forecast at the prior close).
    panel = pd.read_csv(f"{OUT}/panel.csv", parse_dates=["date"])
    har = panel.set_index("ticker")["p_har"]

    rows = []
    for day, ev in markets.groupby("settle_date"):
        ev = ev.sort_values("floor_strike", na_position="first").reset_index(drop=True)
        y = (ev["result"] == "yes").values
        if y.sum() != 1 or not ev["ticker"].isin(har.index).all():
            continue                                  # keep the same days as the main panel
        prior = spx.index[spx.index < day][-1]
        p_har = har.reindex(ev["ticker"]).values
        for label, off, hour in SNAPSHOTS:
            snap = ts(prior if off == -1 else day, hour)
            p, width = kalshi_probs_at(candles, ev, snap)
            if p is None:
                continue
            rows.append({"date": day, "snapshot": label, "mid_sum": width,
                         "ll_kalshi": -np.log(max(p[y][0], EPS)),
                         "ll_har": -np.log(max(p_har[y][0], EPS)),
                         "brier_kalshi": ((p - y) ** 2).sum()})
    df = pd.DataFrame(rows)

    # Only days quoted at every snapshot, so each row compares the same days.
    n_snaps = df.groupby("date")["snapshot"].nunique()
    df = df[df["date"].isin(n_snaps[n_snaps == len(SNAPSHOTS)].index)]
    df["diff"] = df["ll_kalshi"] - df["ll_har"]       # < 0 means Kalshi beats HAR
    order = [s[0] for s in SNAPSHOTS]
    summary = df.groupby("snapshot").agg(
        days=("date", "nunique"),
        median_mid_sum=("mid_sum", "median"),
        ll_kalshi=("ll_kalshi", "mean"),
        ll_har=("ll_har", "mean"),
        kalshi_minus_har=("diff", "mean"),
        se=("diff", lambda d: d.std(ddof=1) / np.sqrt(len(d))),
    ).reindex(order)
    summary.to_csv(f"{OUT}/snapshot_scores.csv")
    print(summary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(order))
    ax.errorbar(x, summary["kalshi_minus_har"], yerr=1.96 * summary["se"], fmt="o-", capsize=3,
                label="Kalshi minus HAR (95% CI)")
    ax.axhline(0, color="grey", lw=1, ls="--")
    ax.set_xticks(x, order)
    ax.set_ylabel("Log loss difference (below 0 = Kalshi better)")
    ax.set_title("When does Kalshi's price beat a prior-close HAR forecast?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/snapshot_curve.png", dpi=150)
    print(f"Wrote {OUT}/snapshot_scores.csv and snapshot_curve.png")


if __name__ == "__main__":
    main()
