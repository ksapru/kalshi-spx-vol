"""S&P 500 daily history and a realized-variance proxy built from daily OHLC."""
import numpy as np
import pandas as pd

from config import SPX_START


def load_spx(path=None, start=SPX_START):
    """Daily ^GSPC OHLC. Reads a cached CSV if given, else downloads with yfinance."""
    if path:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        df = yf.download("^GSPC", start=start, auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
            df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df


def add_variance(df):
    """Adds daily returns and a close-to-close realized variance proxy.

    rv = overnight^2 + Garman-Klass intraday variance.
    Daily OHLC is all that's free; Garman-Klass is far less noisy than squared returns.
    """
    out = df.copy()
    o, h, l, c = (np.log(out[k]) for k in ["Open", "High", "Low", "Close"])
    prev_c = c.shift(1)
    out["ret"] = c - prev_c                          # close-to-close log return
    overnight = (o - prev_c) ** 2
    gk = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    out["rv"] = overnight + gk.clip(lower=0)
    return out.dropna()
