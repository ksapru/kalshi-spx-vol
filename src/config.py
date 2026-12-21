"""All settings in one place. Everything here is fixed BEFORE looking at results."""

# Kalshi
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = "KXINX"  # daily S&P 500 close, range brackets

# "Evening before" snapshot: 11 PM New York time on the prior trading day.
# KXINX markets usually open at 10:30 PM ET the night before (checked open_time), so 8 PM has no quotes.
SNAPSHOT_HOUR_ET = 23

# Fees. Kalshi trading fee per fill = ceil_to_cent(FEE_RATE * contracts * P * (1 - P)).
# Checked GET /series/KXINX on 2026-12-20: fee_type=quadratic, fee_multiplier=1 -> standard 0.07.
FEE_RATE = 0.07

# Pre-registered trading rule (set before seeing any Kalshi results).
EDGE_THRESHOLD = 0.05   # trade only if model prob beats the price we would pay by >= 5 cents
CONTRACTS_PER_TRADE = 1  # flat size, no sizing optimization

# Models
BASELINE_WINDOW = 20     # trading days, constant-volatility baseline
HAR_MIN_HISTORY = 500    # trading days of history required before the first HAR fit
SPX_START = "2005-01-01" # S&P history used to fit HAR (all of it strictly before each forecast day)

# Scoring
EPS = 1e-6               # floor for log loss so a 0 probability doesn't give infinity
