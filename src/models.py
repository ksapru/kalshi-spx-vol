"""Next-day volatility forecasts. Every forecast for day t uses data up to day t-1's close only."""
import numpy as np
import pandas as pd

from config import BASELINE_WINDOW, HAR_MIN_HISTORY


def baseline_sigma(spx, day):
    """Constant volatility: std of the last 20 daily log returns before `day`."""
    hist = spx.loc[spx.index < day, "ret"].tail(BASELINE_WINDOW)
    return float(hist.std(ddof=1))


def har_features(rv):
    """HAR regressors on log variance: yesterday, last-week mean, last-month mean."""
    lrv = np.log(rv)
    return pd.DataFrame({
        "d": lrv,
        "w": lrv.rolling(5).mean(),
        "m": lrv.rolling(22).mean(),
    })


def har_sigma(spx, day):
    """HAR-RV on log variance, fit by OLS on all history strictly before `day`.

    Model: log rv[t+1] = b0 + bd*d[t] + bw*w[t] + bm*m[t] + e
    Forecast variance = exp(fitted + 0.5 * resid_var)  (lognormal mean correction).
    """
    hist = spx.loc[spx.index < day]
    if len(hist) < HAR_MIN_HISTORY:
        return np.nan
    X = har_features(hist["rv"])
    y = np.log(hist["rv"]).shift(-1)          # tomorrow's log rv, aligned to today's features
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    A = np.column_stack([np.ones(len(data)), data[["d", "w", "m"]].values])
    beta, *_ = np.linalg.lstsq(A, data["y"].values, rcond=None)
    resid_var = np.var(data["y"].values - A @ beta, ddof=4)
    x_last = np.r_[1.0, X.iloc[-1][["d", "w", "m"]].values]   # features as of day-1's close
    var_fc = np.exp(x_last @ beta + 0.5 * resid_var)
    return float(np.sqrt(var_fc))
