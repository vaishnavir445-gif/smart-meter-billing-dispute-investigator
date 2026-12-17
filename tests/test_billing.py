import pandas as pd
import pytest

import pipeline as P

d = pd.Timestamp


@pytest.mark.parametrize("units,expected", [(50, 285.0), (250, 1560.0), (400, 2910.0)])
def test_slab_charges_r2025(units, expected):
    v, _ = P.compute_bill(units, "Residential", d(2026, 1, 15), d(2026, 2, 14))
    assert v == pytest.approx(expected, abs=0.01)


def test_zero_units_bills_fixed_charge_only():
    v, _ = P.compute_bill(0, "Commercial", d(2026, 1, 15), d(2026, 2, 14))
    assert v == pytest.approx(150.0)


def test_proration_across_tariff_change():
    v, parts = P.compute_bill(181.3, "Residential", d(2026, 3, 15), d(2026, 4, 15))
    assert len(parts) == 2
    assert sum(p["units"] for p in parts) == pytest.approx(181.3, abs=0.05)
    fixed, _ = P.compute_bill(0, "Residential", d(2026, 3, 15), d(2026, 4, 15))
    assert fixed == pytest.approx(64.51, abs=0.01)


def test_tariff_boundary():
    assert P.tariff_for("Residential", d(2026, 3, 31)).name == "R-2025"
    assert P.tariff_for("Residential", d(2026, 4, 1)).name == "R-2026"


def test_billing_state_restores_globals():
    before = P.tariffs.copy()
    with P.billing_state(None, [d(2026, 1, 1), d(2026, 2, 1), d(2026, 3, 1)]):
        assert P.N_CYCLES == 2
    assert P.N_CYCLES == 9 and P.tariffs.equals(before)
