# Pricing Kalshi's S&P 500 range contracts with a volatility forecast
Krish Sapru · Square Kettle Round 2

**Answer:** No. A better volatility forecast does not beat a properly quoted Kalshi market: on the 120 days with a tight 11 PM book, HAR, the baseline and Kalshi are statistically tied, and the pre-registered trading rule made +$5.02 on 200 trades (se $0.042 per day), indistinguishable from zero.
The night-before book is mostly too thin to price. It tightens by 9 AM, and from then on Kalshi beats the prior-close HAR forecast (log loss −0.13, se 0.04), widening through the day.

**Method and data.** S&P 500 daily OHLC (Yahoo Finance, 2005 to Dec 18, 2026). Kalshi daily S&P range markets `INX` and successor `KXINX`: 19,526 brackets over 709 days (May 2022 to Dec 2026), with hourly bid/ask from the public API. Tomorrow's log return is Normal(0, σ), integrated over each bracket. σ comes from HAR-RV on log variance (overnight² + Garman-Klass proxy, refit daily on all history before *t*) or a 20-day stdev baseline. Kalshi's probability is the bid/ask midpoint at 11 PM ET the night before, rescaled to sum to 1 (markets open at 10:30 PM, so 8 PM had no quotes). No look-ahead, and the whole Kalshi period is out of sample: nothing is fit on Kalshi data, and the 5¢ threshold, 1-contract size and fee (standard 0.07 quadratic, confirmed via the series API) were fixed before the first scored run.

**Results** (log loss; lower is better)

| | All 709 days | 120 tight-book days |
|---|---|---|
| HAR-RV | 2.174 | 2.050 |
| Baseline (20-day) | 2.245 | 2.050 |
| Kalshi 11 PM mid | 2.804 | 2.018 |

On Brier, Kalshi is slightly worse even on tight days (0.830 vs 0.809), so neither metric shows a clear winner there. On a median night the midpoints sum to 2.35 (many brackets 0¢ bid, 10 to 20¢ ask), so "tight book" means a sum of 0.8 to 1.25. Trading (buy at the ask or 1 − bid when the edge is ≥ 5¢, pay the taker fee, hold to settlement): HAR +$5.02 after $2.77 fees on 200 trades; baseline +$1.29 on 226. Standard errors are over days, since same-day brackets are correlated.

**When the market becomes informative** (`snapshots.py`): Kalshi minus HAR log loss on the same days is +0.62 at 11 PM, +0.52 at 6 AM, **−0.13 at 9 AM**, −0.55 at noon and −0.97 at 3 PM. The flip coincides with the book tightening (midpoint sum 2.1 to 1.25). Part of it is information HAR lacks: overnight futures moves.

**What didn't work.** The planned 8 PM snapshot (no markets yet). Reading wide-book midpoints as probabilities, which mostly measures spread width. A first quality filter that kept only 113 days. The trading edge, which is small next to spread and fees and consistent with noise.

**With another week.**
1. Give the model the 9 AM market's information: re-center on the overnight ES move and test whether Kalshi still wins. If not, the gap is information, not skill.
2. Fat tails (Student-t or empirical residuals), scored on tail brackets.
3. 5-minute realized variance, plus FOMC, CPI and jobs-day flags.
4. Realistic fills: book depth and resting orders inside the spread.
5. A live monitor comparing paper P&L to this backtest.

**AI tools.** Claude Code wrote the pipeline, pulled the data, ran the analysis and drafted this write-up; ChatGPT formatted the document; I used Gemini for research. I reviewed the code and results and directed the snapshot-time extension.

**Time spent.** 5 hours
