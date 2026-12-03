"""Desk rule: every valuation is validated against a case with a known
solution before it is published. These tests are those cases.

Fast by default; ``pytest -m slow`` runs the full-size reproductions."""
import math
from datetime import date

import numpy as np
import pytest

from gas_storage import engine as E
from gas_storage import ly_vath_pham as LVP
from gas_storage import market as MK
from gas_storage import models as Mo


# ---------------------------------------------------------------------------
# 1. Ly Vath & Pham (2007): closed-form two-regime switching
# ---------------------------------------------------------------------------
def test_lvp_closed_form_is_smooth_fit():
    x_star, A, v = LVP.closed_form()
    assert x_star == pytest.approx(0.7191, abs=1e-4)          # notebook 01
    eps = 1e-6
    weak = v[0]
    # continuity and C1 at the threshold
    assert weak(x_star - eps) == pytest.approx(weak(x_star + eps), abs=1e-5)
    d_left = (weak(x_star - eps) - weak(x_star - 2 * eps)) / eps
    d_right = (weak(x_star + 2 * eps) - weak(x_star + eps)) / eps
    assert d_left == pytest.approx(d_right, rel=1e-3)


@pytest.mark.parametrize("X0", [0.5, 1.0, 2.0])
def test_lvp_scheme_matches_closed_form(X0):
    """Below and above the threshold x* = 0.719. README claim: error < 0.5%."""
    cfg = dict(LVP.CFG, T_horizon=45.0, M=1500, N=5000)
    _, _, v = LVP.closed_form()
    vn = LVP.run_switching(X0, cfg, rng=np.random.default_rng(1))
    ve = np.array([v[i](X0) for i in range(2)])
    assert np.all(np.abs(vn - ve) / ve < 5e-3)


@pytest.mark.slow
def test_lvp_full_config_reproduces_notebook():
    """Notebook 01, X0 = 0.30, full config: weak 3.4441, strong 4.2217."""
    vn = LVP.run_switching(0.3, LVP.CFG, rng=np.random.default_rng(1))
    assert vn == pytest.approx([3.4441, 4.2217], abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Carmona & Ludkovski (2010), Model 1
# ---------------------------------------------------------------------------
def _carmona(ain, aout, N=2000, N_eval=8000, n_grid=30, **over):
    phys = Mo.make_ex1(Mo.ex1_params(ain, aout, **over))
    cfg = {"M": Mo.adaptive_M(ain, aout), "N": N, "N_eval": N_eval, "n_grid": n_grid,
           "degree": 4, "ridge": 1e-4}
    return E.price(phys, cfg)


def test_carmona_reference_case():
    """Reference case (a_in=0.06, a_out=0.25): paper 9.35, notebook 9.29 ± 0.09."""
    res = _carmona(0.06, 0.25)
    assert round(res["value"], 2) == 9.29              # notebook 02, Table 3
    assert abs(res["value"] - 9.35) / 9.35 < 0.015
    assert res["tvr"] < res["value"] + res["ci95"]     # LS low bias of the point value


@pytest.mark.slow
@pytest.mark.parametrize("ain,aout,target,notebook,tol", [
    (0.03, 0.125, 4.75, 4.47, 0.07),   # known truncation bias of the degree-4 basis
    (0.12, 0.25, 12.33, 12.60, 0.03),
])
def test_carmona_table3(ain, aout, target, notebook, tol):
    res = _carmona(ain, aout)
    assert round(res["value"], 2) == notebook
    assert abs(res["value"] - target) / target < tol


@pytest.mark.slow
@pytest.mark.parametrize("key", list(Mo.TABLE4))
def test_carmona_table4_monotonicity(key):
    vals = [_carmona(0.06, 0.25, **{key: float(v)})["value"] for v, _ in Mo.TABLE4[key]]
    diffs = np.diff(vals)
    assert np.all(diffs > 0) if key == "C_max" else np.all(diffs < 0)


# ---------------------------------------------------------------------------
# 3. Market model: deterministic limit = exact intrinsic value
# ---------------------------------------------------------------------------
VAL = date(2026, 12, 3)
START, END = date(2027, 4, 1), date(2028, 4, 1)


def seasonal_curve():
    months = [date(2027, m, 1) for m in range(1, 13)] + [date(2028, m, 1) for m in range(1, 4)]
    return MK.ForwardCurve(VAL, months, [3.0 + 0.6 * np.cos(2 * np.pi * (m.month - 1) / 12)
                                         for m in months])


def test_intrinsic_two_price_closed_form():
    """Fill in 28 days at a (January), empty in 28 days at b (February), r = 0:
    value = b - a (1 + fuel) - costs."""
    a, b = 2.0, 3.5
    curve = MK.ForwardCurve(date(2027, 1, 1), [date(2027, 1, 1), date(2027, 2, 1)], [a, b])
    fac = MK.Facility(inj_days=28, wd_days=28, cost_in=0.02, cost_out=0.03, fuel_in=0.01)
    phys = MK.make_market_storage(curve, fac, date(2027, 1, 1), date(2027, 1, 1),
                                  date(2027, 3, 1), kappa=5.0, sigma=0.5, r=0.0)
    val, sched = MK.intrinsic_value(phys, fac)
    assert val == pytest.approx(b - a * 1.01 - 0.02 - 0.03, abs=1e-9)
    assert sched["c"].max() == pytest.approx(1.0)
    assert np.all(sched["action"][31:59] == 1)                # empty in February
    # no spread after costs => do nothing
    curve0 = MK.ForwardCurve(date(2027, 1, 1), [date(2027, 1, 1), date(2027, 2, 1)], [a, a])
    phys0 = MK.make_market_storage(curve0, fac, date(2027, 1, 1), date(2027, 1, 1),
                                   date(2027, 3, 1), kappa=5.0, sigma=0.5, r=0.0)
    assert MK.intrinsic_value(phys0, fac, return_schedule=False) == 0.0


def test_market_simulation_is_centred_on_forward():
    phys = MK.make_market_storage(seasonal_curve(), MK.Facility(), VAL, START, END,
                                  kappa=10.0, sigma=0.8)
    S = phys["simulate"](phys["M"], 40000, np.random.default_rng(0))
    rel = S.mean(axis=1) / phys["F"] - 1
    assert np.max(np.abs(rel)) < 0.02          # E[S_t] = F(0, t), MC error ~0.4%


def test_lsmc_deterministic_limit_equals_intrinsic():
    """sigma -> 0: the LSMC value must be the exact intrinsic value."""
    out = MK.value_split(seasonal_curve(), MK.Facility(), VAL, START, END,
                         kappa=5.0, sigma=1e-3, N=300, N_eval=2000, n_grid=25)
    assert out["intrinsic"] == pytest.approx(0.9023, abs=1e-4)
    assert abs(out["extrinsic"]) / out["intrinsic"] < 0.01


def test_extrinsic_positive_with_volatility():
    out = MK.value_split(seasonal_curve(), MK.Facility(), VAL, START, END,
                         kappa=10.0, sigma=0.5, N=500, N_eval=4000, n_grid=25)
    assert out["extrinsic"] > 2 * out["ci95"]


def test_calibrate_ou_recovers_parameters():
    kappa, sigma, dt = 8.0, 0.6, 1 / 252
    rng = np.random.default_rng(3)
    b = math.exp(-kappa * dt)
    s = sigma * math.sqrt((1 - b * b) / (2 * kappa))
    y = np.empty(252 * 20); y[0] = math.log(3.0)
    for k in range(1, len(y)):
        y[k] = y[k - 1] * b + math.log(3.0) * (1 - b) + s * rng.standard_normal()
    k_hat, s_hat, _ = MK.calibrate_ou(np.exp(y))
    assert k_hat == pytest.approx(kappa, rel=0.35)      # kappa is notoriously noisy
    assert s_hat == pytest.approx(sigma, rel=0.05)


def test_misaligned_inventory_grid_is_refused():
    """Regression for a silent failure: hat nodes off the regression grid made
    the backward recursion unstable (value about 30 times too small)."""
    phys = MK.make_market_storage(seasonal_curve(), MK.Facility(), VAL, START, END,
                                  kappa=10.0, sigma=0.5)
    with pytest.raises(ValueError):
        MK.lsmc_value(phys, N=50, N_eval=100, n_grid=31)
