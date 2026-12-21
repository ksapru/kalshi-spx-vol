"""Step 2: score model, baseline and Kalshi; run the pre-registered trading rule.
Run: python src/evaluate.py   (after fetch.py)
"""
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brackets import bracket_probs
from config import EDGE_THRESHOLD, CONTRACTS_PER_TRADE, FEE_RATE, EPS
from fetch import snapshot_ts
from models import baseline_sigma, har_sigma
from spx import load_spx, add_variance

HERE = os.path.dirname(__file__)
DATA, OUT = f"{HERE}/../data", f"{HERE}/../out"


def kalshi_fee(price, contracts=CONTRACTS_PER_TRADE):
    """Kalshi taker fee, rounded up to the next cent."""
    return math.ceil(FEE_RATE * contracts * price * (1 - price) * 100 - 1e-9) / 100


def quotes_at_snapshot(candles, tickers, snap):
    """Last hourly bid/ask at or before the snapshot for each ticker (NaN if no quote)."""
    c = candles[candles["ticker"].isin(tickers) & (candles["end_ts"] <= snap)]
    c = c.dropna(subset=["yes_bid", "yes_ask"]).sort_values("end_ts")
    last = c.groupby("ticker").last()
    return last.reindex(tickers)[["yes_bid", "yes_ask"]]


def build_panel(spx, markets, candles):
    """One row per (day, bracket): outcome, the three probabilities, and the quotes."""
    rows = []
    for day, ev in markets.groupby("settle_date"):
        if day not in spx.index:
            continue
        snap = snapshot_ts(spx.index.values, day)
        prev_day = spx.index[spx.index < day][-1]
        last_close = spx.loc[prev_day, "Close"]           # known by the 11 PM snapshot
        ev = ev.sort_values("floor_strike", na_position="first").reset_index(drop=True)
        y = (ev["result"] == "yes").astype(int).values
        if y.sum() != 1:
            continue                                      # malformed event, skip

        q = quotes_at_snapshot(candles, ev["ticker"].tolist(), snap)
        mid = ((q["yes_bid"] + q["yes_ask"]) / 2).fillna(0).values   # unquoted tails ~ 0
        if mid.sum() == 0:
            continue                                      # no quotes at all that evening
        # The 11 PM book is often wide (bid 0, ask 10-20c on many brackets), so midpoints can sum to
        # well over 1. We rescale to 1 for scoring, and flag "tight book" days for a robustness check.
        tight = 0.8 <= mid.sum() <= 1.25
        p_mkt = mid / mid.sum()

        s_base = baseline_sigma(spx, day)
        s_har = har_sigma(spx, day)
        if np.isnan(s_har):
            continue
        p_base = bracket_probs(ev, last_close, s_base)
        p_har = bracket_probs(ev, last_close, s_har)

        for i in range(len(ev)):
            rows.append({
                "date": day, "ticker": ev.loc[i, "ticker"], "y": y[i],
                "p_kalshi": p_mkt[i], "p_baseline": p_base[i], "p_har": p_har[i],
                "bid": q["yes_bid"].iloc[i], "ask": q["yes_ask"].iloc[i],
                "sigma_har": s_har, "sigma_base": s_base, "mid_sum": mid.sum(), "tight_book": tight,
            })
    return pd.DataFrame(rows)


def scores(panel):
    """Multiclass Brier (sum over brackets, averaged over days) and log loss of the realized bracket."""
    out = {}
    for name in ["har", "baseline", "kalshi"]:
        p = panel[f"p_{name}"].clip(EPS, 1)
        brier = ((panel[f"p_{name}"] - panel["y"]) ** 2).groupby(panel["date"]).sum().mean()
        logloss = -np.log(p[panel["y"] == 1]).mean()
        out[name] = {"brier": brier, "log_loss": logloss}
    return pd.DataFrame(out).T


def trade(panel, model="p_har"):
    """Pre-registered rule: buy YES if model - ask >= threshold; buy NO if bid - model >= threshold.
    Pay the quoted price plus fee; payoff $1 if right. Flat size."""
    trades = []
    for _, r in panel.dropna(subset=["bid", "ask"]).iterrows():
        p = r[model]
        if p - r["ask"] >= EDGE_THRESHOLD and r["ask"] > 0:
            cost, payoff, side = r["ask"], r["y"], "yes"
        elif r["bid"] - p >= EDGE_THRESHOLD and r["bid"] < 1:
            cost, payoff, side = 1 - r["bid"], 1 - r["y"], "no"
        else:
            continue
        fee = kalshi_fee(cost)
        pnl = CONTRACTS_PER_TRADE * (payoff - cost) - fee
        trades.append({"date": r["date"], "ticker": r["ticker"], "side": side,
                       "price": cost, "fee": fee, "pnl": pnl})
    return pd.DataFrame(trades)


def calibration_plot(panel, path):
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="perfect")
    for name, color in [("har", "C0"), ("baseline", "C1"), ("kalshi", "C2")]:
        b = pd.cut(panel[f"p_{name}"], bins, include_lowest=True)
        g = panel.groupby(b, observed=True).agg(p=(f"p_{name}", "mean"), y=("y", "mean"), n=("y", "size"))
        g = g[g["n"] >= 10]
        ax.plot(g["p"], g["y"], "o-", color=color, label=name)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration, all brackets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(data=DATA, out=OUT):
    os.makedirs(out, exist_ok=True)
    spx = add_variance(load_spx(f"{data}/spx.csv"))
    markets = pd.read_csv(f"{data}/markets.csv", parse_dates=["settle_date"])
    candles = pd.read_csv(f"{data}/candles.csv")

    panel = build_panel(spx, markets, candles)
    panel.to_csv(f"{out}/panel.csv", index=False)
    days = panel["date"].nunique()
    print(f"Scored {days} days, {len(panel)} bracket-days, "
          f"{panel['date'].min().date()} to {panel['date'].max().date()}\n")

    sc = scores(panel)
    sc_tight = scores(panel[panel["tight_book"]])
    pd.concat({"all_days": sc, "tight_book_days": sc_tight}).to_csv(f"{out}/scores.csv")
    print("Lower is better (Brier summed over brackets per day; log loss of realized bracket):")
    print(f"All days ({days}):"); print(sc.round(4))
    print(f"\nTight-book days only ({panel.loc[panel.tight_book, 'date'].nunique()}), midpoints sum to 0.8-1.25:")
    print(sc_tight.round(4), "\n")

    for model in ["p_har", "p_baseline"]:
        t = trade(panel, model)
        t.to_csv(f"{out}/trades_{model[2:]}.csv", index=False)
        if len(t):
            daily = t.groupby("date")["pnl"].sum()
            print(f"{model[2:]}: {len(t)} trades on {daily.size} days, "
                  f"P&L ${t['pnl'].sum():.2f} after ${t['fee'].sum():.2f} fees, "
                  f"win rate {(t['pnl'] > 0).mean():.0%}, "
                  f"mean per day ${daily.mean():.3f} (se ${daily.std(ddof=1)/np.sqrt(daily.size):.3f}; "
                  f"days, not trades, since same-day brackets are correlated)")
        else:
            print(f"{model[2:]}: no trades")

    calibration_plot(panel, f"{out}/calibration.png")
    print(f"\nWrote {out}/scores.csv, trades_*.csv, calibration.png")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3]) if len(sys.argv) > 1 else main()
