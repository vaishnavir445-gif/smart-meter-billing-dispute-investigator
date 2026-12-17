import numpy as np
import pandas as pd

import realdata

DATES = [pd.Timestamp(2026, m, 15) for m in range(1, 11)]


def test_daily_series_is_clean():
    s = realdata.load_daily()
    assert s.notna().all() and (s > 0).all() and len(s) > 1400


def test_cycle_units_shape_level_and_determinism():
    base = np.full(20, 180.0)
    a = realdata.sample_cycle_units(np.random.default_rng(1), DATES, base)
    b = realdata.sample_cycle_units(np.random.default_rng(1), DATES, base)
    assert a.shape == (20, 9) and np.array_equal(a, b)
    assert abs(a.mean() - 180) < 15                        # rescaled to the requested level
    assert (a > 0).all()


def test_trajectories_are_not_clones():
    a = realdata.sample_cycle_units(np.random.default_rng(2), DATES, np.full(30, 180.0))
    assert len({tuple(r) for r in a}) == 30
