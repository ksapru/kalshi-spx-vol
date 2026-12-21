# Pricing Kalshi's S&P 500 range contracts with a volatility forecast

Does a HAR-RV volatility forecast price Kalshi's daily S&P 500 brackets (`KXINX`) better than the market does at 11 PM ET the night before?

## Run

```bash
pip install -r requirements.txt
cd src
python fetch.py       # downloads ^GSPC (yfinance) + settled KXINX markets and hourly quotes (Kalshi public API, no key)
python evaluate.py    # writes out/scores.csv, out/trades_*.csv, out/calibration.png
python snapshots.py   # extension: Kalshi vs HAR at 11 PM, 6 AM, 9 AM, 10 AM, 12 PM, 3 PM (~20 min download)
```

Pipeline test on fake data with known volatility (no network needed):

```bash
python tests/make_synthetic.py
cd src && python evaluate.py ../data_synth ../out_synth
```

## Files

| File | What it does |
|---|---|
| `src/config.py` | Every setting, fixed before looking at results: snapshot time, fee rate, trade threshold, windows |
| `src/spx.py` | S&P daily OHLC and the variance proxy (overnight² + Garman-Klass) |
| `src/models.py` | Baseline (20-day stdev) and HAR-RV on log variance, refit daily on data before the forecast day |
| `src/brackets.py` | Volatility forecast to bracket probabilities (normal log return, zero mean) |
| `src/kalshi.py` | Kalshi API: settled markets (historical + live endpoints) and hourly candles |
| `src/fetch.py` | Downloads and caches everything in `data/` |
| `src/evaluate.py` | Builds the day×bracket panel, scores, trading rule, calibration plot |
| `src/snapshots.py` | Extension: scores Kalshi at several times of day to find when its price becomes informative |
| `tests/make_synthetic.py` | Fake data where the "market" overprices vol by 15%, to check the code |

## Design choices (and why)

- **No look-ahead.** The forecast for day *t* uses S&P data through *t−1*'s close only. HAR is refit every day on all history strictly before *t*. Kalshi quotes are the last hourly bid/ask at or before 11 PM ET on *t−1* (markets usually open at 10:30 PM ET the night before).
- **Whole Kalshi sample is out of sample.** Nothing is tuned on Kalshi data. HAR coefficients come from S&P history only; the threshold and fee are set in `config.py` before the first run.
- **Kalshi's probability** = bid/ask midpoint per bracket, rescaled to sum to 1; unquoted brackets count as 0. The 11 PM book is often wide (midpoints sum to ~2.4 on a median day), so results are also reported on "tight book" days where they sum to 0.8 to 1.25.
- **Markets.** Series `INX` (2022 to Oct 2024) and its renamed successor `KXINX`; the settlement date comes from the event ticker. Weekly/monthly/one-off series are excluded.
- **Trading rule (pre-registered).** Buy YES at the ask if model − ask ≥ 5¢; buy NO at (1 − bid) if bid − model ≥ 5¢. One contract, hold to settlement, pay Kalshi's taker fee `ceil(rate × C × P × (1−P))`.
- **Scores.** Multiclass Brier (sum over a day's brackets, averaged over days) and log loss of the bracket that actually settled YES.
- **Uncertainty.** P&L standard error is computed over days, not trades, because same-day brackets are correlated.

## Known limitations

- Normal returns with zero mean: no fat tails or skew, so the tails are likely underpriced by the model.
- Daily OHLC only: Garman-Klass is a proxy for true intraday realized variance.
- Hourly candles: the "11 PM" quote can be up to an hour stale; a quiet book means a stale midpoint.
- Taker fills at the quoted ask/bid assume the quote had size; no depth check.
