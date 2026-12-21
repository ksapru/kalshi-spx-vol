"""Step 1: download everything once and cache it in data/. Run: python src/fetch.py"""
import os
import pandas as pd

import kalshi
from config import SNAPSHOT_HOUR_ET
from spx import load_spx

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def snapshot_ts(spx_dates, settle_date):
    """Unix time of SNAPSHOT_HOUR_ET (11 PM) New York on the trading day before settle_date."""
    prior = spx_dates[spx_dates < settle_date]
    if len(prior) == 0:
        return None
    t = pd.Timestamp(prior[-1]).replace(hour=SNAPSHOT_HOUR_ET).tz_localize("America/New_York")
    return t.timestamp()


def main():
    os.makedirs(DATA, exist_ok=True)

    spx = load_spx()
    spx.to_csv(f"{DATA}/spx.csv")
    print(f"S&P 500: {len(spx)} days, {spx.index[0].date()} to {spx.index[-1].date()}")

    mk = kalshi.fetch_markets()
    mk.to_csv(f"{DATA}/markets.csv", index=False)
    print(f"Kalshi: {len(mk)} markets across {mk['event_ticker'].nunique()} days")

    # Only the hours just before the snapshot: a 30-hour window ending at the snapshot.
    # ~20k small requests, so run 8 at a time (Kalshi's basic read limit is about 20 per second).
    from concurrent.futures import ThreadPoolExecutor

    def one(m):
        snap = snapshot_ts(spx.index.values, m["settle_date"])
        if snap is None:
            return None
        return kalshi.fetch_candles(m["ticker"], m["_source"], snap - 30 * 3600, snap)

    # Save in chunks of 1000 so a crash can resume where it stopped.
    parts = f"{DATA}/candle_parts"
    os.makedirs(parts, exist_ok=True)
    rows = [m for _, m in mk.iterrows()]
    failed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), 1000):
            part = f"{parts}/{start:06d}.csv"
            if os.path.exists(part):
                continue
            chunk = rows[start:start + 1000]
            got = list(pool.map(one, chunk))
            failed += [m["ticker"] for m, c in zip(chunk, got) if c is None]
            ok = [c for c in got if c is not None and len(c)]
            (pd.concat(ok) if ok else pd.DataFrame()).to_csv(part, index=False)
            print(f"  candles {start + len(chunk)}/{len(rows)}, failed so far {len(failed)}", flush=True)
    files = sorted(f for f in os.listdir(parts) if f.endswith(".csv"))
    frames = [pd.read_csv(f"{parts}/{f}") for f in files if os.path.getsize(f"{parts}/{f}") > 1]
    pd.concat(frames).to_csv(f"{DATA}/candles.csv", index=False)
    print(f"failed tickers: {len(failed)}", failed[:10])
    print("done")


if __name__ == "__main__":
    main()
