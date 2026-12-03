"""Market version of the storage model: a facility valued against a real
forward curve.

Price model (one factor, forward-consistent):

    S_t = F(0, t) * exp(Y_t - v(t) / 2),   dY = -kappa Y dt + sigma dW,  Y_0 = 0,
    v(t) = sigma^2 / (2 kappa) * (1 - exp(-2 kappa t)),

so ``E[S_t] = F(0, t)``: the simulated spot is centred on today's forward
curve, whatever ``kappa`` and ``sigma``. Time step = one day.

Facility in normalised units: working capacity 1 (multiply values by the
capacity in MMBtu to get dollars). Rates are expressed as the number of days to
fill (``inj_days``) and to empty (``wd_days``) at full rate. Variable costs are
in $/MMBtu, fuel as a fraction of injected volume. Operations are only allowed
in ``[start, end)``; before ``start`` the facility just waits (the price keeps
moving, which is part of the extrinsic value).

Two values against the same curve and the same cash-flow convention:

- :func:`intrinsic_value`: exact dynamic programming on the deterministic curve
  (the value locked in today by hedging a static schedule with forwards).
- :func:`lsmc_value`: decoupled LSMC (:mod:`gas_storage.engine`) under the
  price model above. ``extrinsic = lsmc - intrinsic``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from . import engine as E


# ---------------------------------------------------------------------------
# Forward curve
# ---------------------------------------------------------------------------
@dataclass
class ForwardCurve:
    """Monthly forward curve: ``months[k]`` is the first day of the delivery
    month, ``prices[k]`` the settlement price for that month ($/MMBtu)."""
    as_of: date
    months: list
    prices: np.ndarray
    source: str = ""
    tickers: list = field(default_factory=list)

    def __post_init__(self):
        order = np.argsort([m.toordinal() for m in self.months])
        self.months = [self.months[i] for i in order]
        self.prices = np.asarray(self.prices, float)[order]
        if self.tickers:
            self.tickers = [self.tickers[i] for i in order]

    def price_on(self, d):
        """Forward price for delivery on day ``d`` (piecewise constant by month).
        Days before the first listed month use the first month (prompt)."""
        key = date(d.year, d.month, 1)
        for m, p in zip(reversed(self.months), reversed(self.prices)):
            if m <= key:
                return float(p)
        return float(self.prices[0])

    def daily(self, start, n_days):
        return np.array([self.price_on(start + timedelta(days=k)) for k in range(n_days)])


# ---------------------------------------------------------------------------
# Facility and model
# ---------------------------------------------------------------------------
@dataclass
class Facility:
    inj_days: int = 120          # days to fill from empty at full rate
    wd_days: int = 60            # days to empty from full at full rate
    cost_in: float = 0.02        # $/MMBtu injected
    cost_out: float = 0.02       # $/MMBtu withdrawn
    fuel_in: float = 0.01        # fraction of injected gas burnt
    C0: float = 0.0              # initial inventory (fraction of capacity)
    capacity_mmbtu: float = 1_000_000.0  # only used to report dollars

    @property
    def rate_in(self):           # per year, in capacity units
        return 365.0 / self.inj_days

    @property
    def rate_out(self):
        return 365.0 / self.wd_days


def ou_variance(kappa, sigma, t):
    return sigma ** 2 / (2 * kappa) * (1 - np.exp(-2 * kappa * np.asarray(t, float)))


def poly_basis(y, c, deg):
    cols = [np.ones_like(y)]
    for d in range(1, deg + 1):
        for i in range(d + 1):
            cols.append(y ** (d - i) * c ** i)
    return np.column_stack(cols)


def hat_basis(y, c, deg, n_nodes):
    """Tensor basis: polynomials of degree ``deg`` in the price deviation ``y``
    times piecewise-linear hat functions in inventory on ``n_nodes`` nodes.

    The value of a storage is piecewise linear and kinked in inventory (rate
    constraints); a global polynomial in ``c`` smooths the kinks and costs
    about 2% of value even without volatility, hats do not."""
    c = np.asarray(c, float)
    h = 1.0 / (n_nodes - 1)
    nodes = np.linspace(0.0, 1.0, n_nodes)
    H = np.maximum(0.0, 1.0 - np.abs(c[:, None] - nodes[None, :]) / h)   # (n, K)
    P = np.vander(y, deg + 1, increasing=True)                            # (n, deg+1)
    return (P[:, :, None] * H[:, None, :]).reshape(len(c), -1)


def make_market_storage(curve, facility, valuation_date, start, end,
                        kappa, sigma, r=0.04, degree=3, basis_kind="hat", n_nodes=13):
    """Physics dict for :mod:`gas_storage.engine` (daily steps from
    ``valuation_date`` to ``end``)."""
    M = (end - valuation_date).days
    if M <= 0 or start < valuation_date or start >= end:
        raise ValueError("need valuation_date <= start < end")
    T = M / 365.0
    dt = T / M
    F = curve.daily(valuation_date, M + 1)             # F[m] for day m
    logF = np.log(F)
    t = np.arange(M + 1) * dt
    v = ou_variance(kappa, sigma, t)
    m_start = (start - valuation_date).days
    active = np.arange(M + 1) >= m_start
    fac = facility

    def simulate(M_, N, rng):
        assert M_ == M, f"this model is built for M={M} daily steps"
        decay = math.exp(-kappa * dt)
        vol = sigma * math.sqrt((1 - decay ** 2) / (2 * kappa))
        Y = np.empty((M + 1, N)); Y[0] = 0.0
        Z = rng.standard_normal((M, N))
        for m in range(M):
            Y[m + 1] = Y[m] * decay + vol * Z[m]
        return F[:, None] * np.exp(Y - 0.5 * v[:, None])

    def basis(g, c, tt):
        m = int(round(tt / dt))
        y = np.log(np.maximum(g, 1e-12)) - logF[m]
        if basis_kind == "hat":
            return hat_basis(y, c, degree, n_nodes)
        return poly_basis(y, np.asarray(c, float), degree)

    def terminal(g, c):
        return np.zeros_like(np.asarray(g, float))   # gas left at the end is worth 0

    def step(j, g, c, dt_, m):
        g = np.asarray(g, float); c = np.asarray(c, float)
        if j == 0 or not active[m]:
            return np.zeros(np.broadcast(g, c).shape), np.broadcast_to(c, np.broadcast(g, c).shape).copy()
        if j == -1:
            rate = np.minimum(fac.rate_in, (1.0 - c) / dt_)
            vol = rate * dt_
            return -vol * (g * (1 + fac.fuel_in) + fac.cost_in), np.clip(c + vol, 0, 1)
        rate = np.minimum(fac.rate_out, c / dt_)
        vol = rate * dt_
        return vol * (g - fac.cost_out), np.clip(c - vol, 0, 1)

    return {"simulate": simulate, "basis": basis, "terminal": terminal, "step": step,
            "step_uses_m": True, "invert": None, "C_max": 1.0, "C0": fac.C0, "r": r,
            "T": T, "K_switch": 0.0, "regime0": 0, "price0": F[0],
            "M": M, "F": F, "m_start": m_start, "dt": dt,
            "basis_kind": basis_kind, "n_nodes": n_nodes,
            "valuation_date": valuation_date, "kappa": kappa, "sigma": sigma}


# ---------------------------------------------------------------------------
# Intrinsic value: exact DP on the deterministic forward curve
# ---------------------------------------------------------------------------
def intrinsic_value(phys, facility, return_schedule=True):
    """Optimal value of operating the facility against the forward curve
    itself (no volatility). Inventory grid aligned on daily volumes, so the DP
    is exact for bang-bang rates. Returns ``(value, schedule)`` where
    ``schedule['c']`` is the inventory path and ``schedule['action']`` the
    action of each day."""
    M, F, dt = phys["M"], phys["F"], phys["dt"]
    disc = math.exp(-phys["r"] * dt)
    L = math.lcm(facility.inj_days, facility.wd_days)
    grid = np.linspace(0.0, 1.0, L + 1)
    V = phys["terminal"](np.full_like(grid, F[M]), grid)
    policy = np.zeros((M, L + 1), dtype=int)
    for m in range(M - 1, -1, -1):
        g = np.full_like(grid, F[m])
        qs = []
        for j in E.REG:
            cf, cn = phys["step"](j, g, grid, dt, m)
            qs.append(cf + disc * np.interp(cn, grid, V))
        qs = np.array(qs)
        policy[m] = qs.argmax(0)
        V = qs.max(0)
    value = float(np.interp(phys["C0"], grid, V))
    if not return_schedule:
        return value
    c = phys["C0"]; cs = [c]; acts = []
    for m in range(M):
        k = int(round(c * L))
        j = E.REG[policy[m, k]]
        _, cn = phys["step"](j, np.array([F[m]]), np.array([c]), dt, m)
        c = float(cn[0]); cs.append(c); acts.append(j)
    return value, {"c": np.array(cs), "action": np.array(acts)}


# ---------------------------------------------------------------------------
# LSMC value and intrinsic / extrinsic split
# ---------------------------------------------------------------------------
def lsmc_value(phys, N=2000, N_eval=20000, n_grid=None, ridge=1e-6,
               seed_backward=83, seed_forward=84):
    """LSMC value of the market model.

    With the hat basis, the regression inventory grid must contain the hat
    nodes: ``(n_grid - 1)`` a multiple of ``(n_nodes - 1)``. Otherwise the
    least-squares projection overshoots between nodes and the error compounds
    over hundreds of daily steps (seen: a value about 30 times too small with
    n_grid=31, n_nodes=13). Default: two grid points per node interval."""
    if phys.get("basis_kind") == "hat":
        k = phys["n_nodes"] - 1
        if n_grid is None:
            n_grid = 2 * k + 1
        if (n_grid - 1) % k:
            raise ValueError(f"n_grid - 1 must be a multiple of n_nodes - 1 = {k} "
                             f"(got n_grid={n_grid}); try {2 * k + 1} or {4 * k + 1}")
    elif n_grid is None:
        n_grid = 31
    cfg = {"M": phys["M"], "N": N, "N_eval": N_eval, "n_grid": n_grid, "ridge": ridge}
    cc = E.train_backward(phys, cfg, np.random.default_rng(seed_backward))
    pv = E.value_forward(phys, cc, cfg, np.random.default_rng(seed_forward))
    m, sd, ic = E.stats(pv)
    return {"value": float(m), "std": float(sd), "ci95": float(ic), "pv": pv,
            "cont_coefs": cc, "cfg": cfg}


def value_split(curve, facility, valuation_date, start, end, kappa, sigma, r=0.04,
                degree=3, basis_kind="hat", n_nodes=13, **lsmc_kw):
    """Intrinsic, LSMC total and extrinsic value, per MMBtu of capacity."""
    phys = make_market_storage(curve, facility, valuation_date, start, end,
                               kappa, sigma, r=r, degree=degree,
                               basis_kind=basis_kind, n_nodes=n_nodes)
    intr, sched = intrinsic_value(phys, facility)
    res = lsmc_value(phys, **lsmc_kw)
    return {"intrinsic": intr, "total": res["value"], "ci95": res["ci95"],
            "extrinsic": res["value"] - intr, "schedule": sched, "phys": phys, "lsmc": res}


# ---------------------------------------------------------------------------
# Calibration of the OU factor on a historical daily price series
# ---------------------------------------------------------------------------
def calibrate_ou(prices, days_per_year=252.0, robust=True, winsor=0.01):
    """AR(1) fit on log prices: ``y_{k+1} = a + b y_k + e``. Returns
    ``(kappa, sigma, info)`` in annual units, with ``dt = 1/days_per_year``.

    Henry Hub spot is dominated by a few winter spikes (on 2024-2026 data, 1%
    of the days carry about two thirds of the variance of daily log returns). A
    Gaussian OU fitted on raw data would turn those spikes into a permanent
    volatility of about 200% and inflate the extrinsic value. With
    ``robust=True`` (default):

    - daily log returns are clipped at their ``winsor`` / ``1 - winsor``
      quantiles before the AR(1) fit (for ``kappa``);
    - ``sigma`` comes from the median absolute deviation of the residuals
      (x 1.4826), i.e. the volatility of a normal day.

    The spikes themselves belong to a jump factor (thesis Model 3), not to
    ``sigma``. ``info`` also reports the raw (non-robust) estimates."""
    y = np.log(np.asarray(prices, float))

    def fit(y0, y1):
        X = np.column_stack([np.ones_like(y0), y0])
        (a, b), *_ = np.linalg.lstsq(X, y1, rcond=None)
        return a, min(b, 1 - 1e-6), y1 - (a + b * y0)

    dt = 1.0 / days_per_year
    y0, y1 = y[:-1], y[1:]
    a_raw, b_raw, e_raw = fit(y0, y1)
    k_raw = -math.log(b_raw) / dt
    s_raw = e_raw.std(ddof=2) * math.sqrt(2 * k_raw / (1 - b_raw ** 2))
    if robust:
        d = y1 - y0
        lo, hi = np.quantile(d, [winsor, 1 - winsor])
        a, b, e = fit(y0, y0 + np.clip(d, lo, hi))
        kappa = -math.log(b) / dt
        s_e = 1.4826 * np.median(np.abs(e - np.median(e)))
    else:
        a, b, e, kappa = a_raw, b_raw, e_raw, k_raw
        s_e = e.std(ddof=2)
    sigma = s_e * math.sqrt(2 * kappa / (1 - b ** 2))
    return kappa, sigma, {"a": a, "b": b, "half_life_days": math.log(2) / kappa * days_per_year,
                          "n": len(y), "kappa_raw": k_raw, "sigma_raw": s_raw,
                          "naive_vol": float(np.std(np.diff(y), ddof=1) * math.sqrt(days_per_year))}
