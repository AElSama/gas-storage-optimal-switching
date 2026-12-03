"""Gas storage valuation by optimal switching (decoupled bivariate LSMC).

Usage from a notebook (Colab or Jupyter), one line:

    !pip install -q git+https://github.com/AElSama/gas-storage-optimal-switching
    import gas_storage as gs

    gs.carmona_check()                       # validation: reference case 9.35
    curve = gs.hh_curve("2027-01", 15)       # Henry Hub strip (public data)
    out = gs.value_split(curve, gs.Facility(), curve.as_of, gs.d("2027-04-01"),
                         gs.d("2028-04-01"), kappa=13.0, sigma=0.78)
    out["intrinsic"], out["extrinsic"], out["total"]
"""
from datetime import date as _date

from .engine import REG, train_backward, value_forward, value_tvr, stats, price, decide, q_values
from .market import (ForwardCurve, Facility, make_market_storage, intrinsic_value, lsmc_value,
                     value_split, calibrate_ou)
from . import models, ly_vath_pham, market, engine

__version__ = "0.1.0"


def d(s):
    """'2027-04-01' -> date."""
    return _date.fromisoformat(s)


def hh_curve(first_month, n_months, refresh=False):
    """Henry Hub monthly futures strip from 'YYYY-MM' over n_months contracts."""
    from .data import fetch_hh_curve
    y, m = map(int, first_month.split("-")[:2])
    return fetch_hh_curve(_date(y, m, 1), n_months, refresh=refresh)


def hh_spot(refresh=False):
    """Henry Hub daily spot (EIA) as a pandas Series."""
    from .data import fetch_hh_spot
    return fetch_hh_spot(refresh=refresh)


def carmona_check(N=2000, N_eval=8000):
    """Reference case of Carmona & Ludkovski (2010): paper 9.35, thesis 9.29.
    Returns the result dict and prints the gap."""
    phys = models.make_ex1(models.ex1_params(0.06, 0.25))
    cfg = {"M": models.adaptive_M(0.06, 0.25), "N": N, "N_eval": N_eval, "n_grid": 30, "ridge": 1e-4}
    res = price(phys, cfg)
    print(f"V0 = {res['value']:.3f} ± {res['ci95']:.3f} (paper 9.35, gap {res['value']/9.35-1:+.1%})")
    return res
