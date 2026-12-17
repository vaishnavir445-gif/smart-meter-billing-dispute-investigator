"""
Real consumption dynamics for the simulator.

The cached file holds one real household's daily kWh (UCI Household Power Consumption, 2006-2010).
Each simulated account gets its own trajectory cut from that series: a random year, a random
calendar shift of up to +/- 45 days, small per-cycle noise, and a rescale to the account's typical
monthly level. This keeps real day-to-day behaviour, seasonality and volatility instead of a
Normal(180, 50) draw. Limitation: all trajectories come from ONE household, so cross-account
diversity is resampled, not independent. Swap `load_daily()` for a multi-household dataset
(e.g. London Smart Meters) to remove that limit.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "uci_household_daily_kwh.csv"


def load_daily(path=None):
    s = pd.read_csv(path or DATA_FILE, parse_dates=["date"], index_col="date")["kwh"]
    return s.asfreq("D").interpolate(limit_direction="both")


def sample_cycle_units(rng, read_dates, base, daily=None, max_shift=45, noise=0.04):
    """kWh per billing cycle for every account: array (n_accounts, n_cycles)."""
    daily = load_daily() if daily is None else daily
    lo, hi = daily.index.min(), daily.index.max()
    years = sorted({y for y in range(lo.year, hi.year + 1)})
    cum = daily.cumsum()
    out = np.zeros((len(base), len(read_dates) - 1))
    for i, b in enumerate(base):
        for _ in range(200):                                   # draw until the whole window fits the data
            y, shift = int(rng.choice(years)), pd.Timedelta(days=int(rng.integers(-max_shift, max_shift + 1)))
            edges = [d.replace(year=y) + shift for d in read_dates]
            if edges[0] - pd.Timedelta(days=1) >= lo and edges[-1] <= hi:
                break
        else:
            raise RuntimeError("no valid window in the daily series")
        c = [cum.loc[e - pd.Timedelta(days=1)] for e in edges]            # kWh used up to the day before each read
        u = np.diff(c) * rng.normal(1, noise, len(c) - 1)
        out[i] = u / u.mean() * b
    return out.clip(5).round(1)
