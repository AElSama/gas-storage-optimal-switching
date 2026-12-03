"""Known-solution checks of the forward deltas (gas_storage.greeks)."""
from datetime import date

import numpy as np
import pytest

from gas_storage import greeks as G
from gas_storage import market as MK

VAL = date(2026, 12, 3)
START, END = date(2027, 4, 1), date(2028, 4, 1)


def seasonal_curve():
    months = [date(2027, m, 1) for m in range(1, 13)] + [date(2028, m, 1) for m in range(1, 4)]
    return MK.ForwardCurve(VAL, months, [3.0 + 0.6 * np.cos(2 * np.pi * (m.month - 1) / 12)
                                         for m in months])


def test_intrinsic_delta_two_price_closed_form():
    """Fill in January, empty in February, r = 0: value = b - a (1 + fuel) - costs,
    so delta_Jan = -(1 + fuel) and delta_Feb = +1 exactly."""
    curve = MK.ForwardCurve(date(2027, 1, 1), [date(2027, 1, 1), date(2027, 2, 1)], [2.0, 3.5])
    fac = MK.Facility(inj_days=28, wd_days=28, cost_in=0.02, cost_out=0.03, fuel_in=0.01)
    phys = MK.make_market_storage(curve, fac, date(2027, 1, 1), date(2027, 1, 1),
                                  date(2027, 3, 1), kappa=5.0, sigma=0.5, r=0.0)
    d = G.intrinsic_deltas(phys, fac, curve)
    assert d == pytest.approx([-1.01, 1.0], abs=1e-12)


def test_intrinsic_delta_matches_finite_differences():
    curve, fac = seasonal_curve(), MK.Facility()
    phys = MK.make_market_storage(curve, fac, VAL, START, END, kappa=5.0, sigma=0.5)
    d = G.intrinsic_deltas(phys, fac, curve)
    fd = G.intrinsic_fd_deltas(curve, fac, VAL, START, END)
    assert np.abs(d - fd).max() < 1e-8
    assert d[:3] == pytest.approx(0.0)                 # Jan-Mar 2027: before the storage year


@pytest.fixture(scope="module")
def trained():
    curve, fac = seasonal_curve(), MK.Facility()
    phys = MK.make_market_storage(curve, fac, VAL, START, END, kappa=10.0, sigma=0.5)
    res = MK.lsmc_value(phys, N=300, N_eval=2000, n_grid=25)
    return curve, fac, phys, res


def test_forward_exposure_reproduces_engine(trained):
    curve, fac, phys, res = trained
    fx = G.forward_exposure(phys, res["cont_coefs"], 2000, np.random.default_rng(84), fac.fuel_in)
    assert np.array_equal(fx["pv"], res["pv"])


def test_pathwise_delta_matches_full_revaluation(trained):
    """Envelope theorem: re-optimising the policy after a bump has no
    first-order effect, so the pathwise delta must match a full revaluation
    (retrained LSMC, same seeds) up to Monte Carlo noise."""
    curve, fac, phys, res = trained
    pw = G.pathwise_deltas(phys, res["cont_coefs"], curve, fac.fuel_in, N_eval=2000)
    fd = G.fd_deltas(curve, fac, VAL, START, END, 10.0, 0.5, contracts=[7, 12],
                     N=300, N_eval=2000, n_grid=25)
    for k, v in fd.items():
        assert v == pytest.approx(pw["delta"][k], abs=0.03)


def test_hedge_gains_are_martingale_and_reduce_risk(trained):
    curve, fac, phys, res = trained
    bt = G.hedge_backtest(phys, res["cont_coefs"], curve, fac.fuel_in, N_train=1000,
                          N_test=1000, through_delivery=True)
    assert abs(bt["hedge_gain_mean"]) < 4 * bt["hedge_gain_se"]
    assert bt["dynamic"].std() < 0.5 * bt["unhedged"].std()
