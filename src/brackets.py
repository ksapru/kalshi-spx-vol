"""Turn a volatility forecast into a probability for each Kalshi bracket."""
import numpy as np
from scipy.stats import norm


def bracket_probs(markets, last_close, sigma):
    """Probability that tomorrow's close lands in each market's range.

    Assumes log return ~ Normal(0, sigma). Kalshi writes a 25-point bracket as
    floor=7975.00, cap=7999.9999 (or 7999.99 on older INX), so cap is the upper edge.
    `markets` rows need strike_type, floor_strike, cap_strike.
    """
    def cdf(level):
        return norm.cdf(np.log(level / last_close) / sigma)

    probs = []
    for _, m in markets.iterrows():
        st, lo, hi = m["strike_type"], m["floor_strike"], m["cap_strike"]
        if st == "between":
            p = cdf(hi) - cdf(lo)
        elif st in ("greater", "greater_or_equal"):
            p = 1 - cdf(lo)
        elif st in ("less", "less_or_equal"):
            p = cdf(hi)
        else:
            p = np.nan
        probs.append(p)
    p = np.array(probs, dtype=float)
    return p / np.nansum(p)   # brackets should tile the line; renormalize any rounding gap
