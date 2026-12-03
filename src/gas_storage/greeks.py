"""Forward deltas of the market storage model, by contract month, and a
delta-hedging backtest.

Delta of contract ``k`` = sensitivity of the value (present value, $ per MMBtu
of capacity) to the price ``F_k`` of that monthly contract. Unit: MMBtu of
contract per MMBtu of capacity (multiply by the capacity to get MMBtu); a
positive delta means the value rises with ``F_k`` (net withdrawal that month),
a negative one that it falls (net injection).

Three ways, from exact to model-dependent:

- :func:`intrinsic_deltas`: exact for the intrinsic value. The intrinsic
  value is a maximum of functions linear in the curve, so (envelope theorem)
  its delta is the discounted net volume of the optimal schedule in month
  ``k``: withdrawn volume minus injected volume grossed up by the fuel.
- :func:`pathwise_deltas`: LSMC delta. In this model ``S_m = F_k exp(Y_m -
  v_m / 2)`` for every day ``m`` of month ``k``, so with the decisions of each
  path held fixed ``dPV/dF_k = sum_{m in k} df_m * dcf_m/dS * S_m / F_k``.
  For an optimal policy, re-optimising after the bump has no first-order
  effect (envelope theorem again): controlled by :func:`fd_deltas`.
- :func:`fd_deltas`: full revaluation (central difference, retrained
  policy, common random numbers). Slow, only used as a control.

:func:`hedge_backtest` simulates the hedge: monthly contracts written on the
model (contract ``k`` settles at the start of its month at the average of the
daily forwards of that month), rebalanced every ``rebalance_days`` with
conditional deltas estimated by regression on independent training paths.
"""
from __future__ import annotations

import math

import numpy as np

from . import engine as E
from . import market as MK


# ---------------------------------------------------------------------------
# Day -> contract mapping (same rule as ForwardCurve.price_on)
# ---------------------------------------------------------------------------
def contract_of_day(curve, valuation_date, n_days):
    """Index into ``curve.months`` of the contract that prices each day."""
    from datetime import date, timedelta
    keys = [m.toordinal() for m in curve.months]
    out = np.empty(n_days, dtype=int)
    for k in range(n_days):
        d = valuation_date + timedelta(days=k)
        key = date(d.year, d.month, 1).toordinal()
        idx = int(np.searchsorted(keys, key, side="right")) - 1
        out[k] = max(idx, 0)
    return out


def _dcf_dS(dc, fuel_in):
    """Derivative of a step's cash flow w.r.t. the price, from the inventory
    change ``dc``: injection pays ``vol (S (1 + fuel) + cost)``, withdrawal
    receives ``vol (S - cost)``."""
    return np.where(dc > 0, -dc * (1.0 + fuel_in), -dc)


def _by_contract(x_m, cod, n_k):
    """Sum a per-day array (M, ...) into contracts (n_k, ...)."""
    out = np.zeros((n_k,) + x_m.shape[1:])
    np.add.at(out, cod, x_m)
    return out


# ---------------------------------------------------------------------------
# Intrinsic deltas (exact)
# ---------------------------------------------------------------------------
def intrinsic_deltas(phys, facility, curve, schedule=None):
    """Exact deltas of the intrinsic value (array of length ``len(curve.months)``)."""
    if schedule is None:
        _, schedule = MK.intrinsic_value(phys, facility)
    M = phys["M"]
    df = np.exp(-phys["r"] * phys["dt"] * np.arange(M))
    g = df * _dcf_dS(np.diff(schedule["c"]), facility.fuel_in)
    cod = contract_of_day(curve, phys["valuation_date"], M)
    return _by_contract(g, cod, len(curve.months))


def bumped_curve(curve, k, h):
    p = curve.prices.copy(); p[k] += h
    return MK.ForwardCurve(curve.as_of, list(curve.months), p, curve.source, list(curve.tickers))


def intrinsic_fd_deltas(curve, facility, valuation_date, start, end, r=0.04, h=1e-3):
    """Control: central differences of the exact intrinsic DP."""
    out = np.zeros(len(curve.months))
    for k in range(len(curve.months)):
        v = []
        for s in (+1, -1):
            ph = MK.make_market_storage(bumped_curve(curve, k, s * h), facility, valuation_date,
                                        start, end, kappa=1.0, sigma=1e-3, r=r)
            v.append(MK.intrinsic_value(ph, facility, return_schedule=False))
        out[k] = (v[0] - v[1]) / (2 * h)
    return out


# ---------------------------------------------------------------------------
# LSMC forward pass that also records the policy's price exposure
# ---------------------------------------------------------------------------
def forward_exposure(phys, cont_coefs, N, rng, fuel_in, S=None):
    """Same decisions and cash flows as :func:`engine.value_forward` (same
    ``rng`` -> same ``pv``), plus ``g[m] = df_m * dcf_m/dS`` (shape (M, N)),
    the inventory before each decision ``c`` (M+1, N) and the paths ``S``."""
    M, dt = phys["M"], phys["dt"]
    disc = math.exp(-phys["r"] * dt)
    if S is None:
        S = phys["simulate"](M, N, rng)
    N = S.shape[1]
    c = np.full(N, phys["C0"], float)
    regime = np.full(N, phys["regime0"])
    reg_arr = np.array(E.REG); idx = np.arange(N)
    pv = np.zeros(N); g = np.zeros((M, N)); cs = np.empty((M + 1, N)); cs[0] = c
    df = 1.0
    for m in range(M):
        qs = np.empty((3, N)); cfs = np.empty((3, N)); cns = np.empty((3, N))
        for k, j in enumerate(E.REG):
            cf, cn = E._step(phys, j, S[m], c, dt, m)
            sw = np.where(regime == j, 0.0, phys["K_switch"])
            qs[k] = cf - sw + phys["basis"](S[m], cn, m * dt) @ cont_coefs[j][m]
            cfs[k] = cf - sw; cns[k] = cn
        b = qs.argmax(0)
        cn = cns[b, idx]
        pv += df * cfs[b, idx]
        g[m] = df * _dcf_dS(cn - c, fuel_in)
        c = cn; cs[m + 1] = c; regime = reg_arr[b]
        df *= disc
    pv += df * phys["terminal"](S[M], c)
    return {"pv": pv, "g": g, "c": cs, "S": S}


def pathwise_deltas(phys, cont_coefs, curve, fuel_in, N_eval=20000, seed=84):
    """LSMC deltas by contract: ``(mean, ci95)`` arrays, plus the forward value."""
    fx = forward_exposure(phys, cont_coefs, N_eval, np.random.default_rng(seed), fuel_in)
    M = phys["M"]
    cod = contract_of_day(curve, phys["valuation_date"], M)
    per_path = _by_contract(fx["g"] * fx["S"][:M] / phys["F"][:M, None], cod, len(curve.months))
    mean = per_path.mean(1)
    ci = 1.96 * per_path.std(1, ddof=1) / math.sqrt(per_path.shape[1])
    return {"delta": mean, "ci95": ci, "value": float(fx["pv"].mean()), "forward": fx}


def fd_deltas(curve, facility, valuation_date, start, end, kappa, sigma, r=0.04,
              rel_bump=0.02, contracts=None, **lsmc_kw):
    """Control: full revaluation (retrained LSMC, same seeds), central
    difference with a relative bump of each contract price."""
    contracts = range(len(curve.months)) if contracts is None else contracts
    out = {}
    for k in contracts:
        h = rel_bump * curve.prices[k]
        v = []
        for s in (+1, -1):
            ph = MK.make_market_storage(bumped_curve(curve, k, s * h), facility, valuation_date,
                                        start, end, kappa, sigma, r=r)
            v.append(MK.lsmc_value(ph, **lsmc_kw)["value"])
        out[k] = (v[0] - v[1]) / (2 * h)
    return out


# ---------------------------------------------------------------------------
# Delta-hedging backtest
# ---------------------------------------------------------------------------
def _contract_prices(phys, S, t, days, live_part=False):
    """Model price at day ``t`` of a monthly swap on ``days``: average of
    ``E_t[S_m]`` (OU factor, forward-consistent); days already past (``m <
    t``) count at their realised price. ``live_part=True`` also returns the
    part of the average still to be fixed (sum over ``m >= t`` divided by the
    number of days), which is what a delta is measured against."""
    kappa, sigma, dt = phys["kappa"], phys["sigma"], phys["dt"]
    v = MK.ou_variance(kappa, sigma, np.arange(phys["M"] + 1) * dt)
    Y_t = np.log(S[t] / phys["F"][t]) + 0.5 * v[t]
    fut, past = days[days >= t], days[days < t]
    tau = (fut - t) * dt
    a = np.exp(-kappa * tau)
    b = np.log(phys["F"][fut]) - 0.5 * v[fut] + 0.5 * MK.ou_variance(kappa, sigma, tau)
    live = np.exp(a[:, None] * Y_t[None, :] + b[:, None]).sum(0) / len(days)
    price = live + S[past].sum(0) / len(days)
    return (price, live) if live_part else price


def hedge_backtest(phys, cont_coefs, curve, fuel_in, intrinsic_delta=None, N_train=4000,
                   N_test=4000, rebalance_days=7, through_delivery=False,
                   seed_train=184, seed_test=284):
    """Delta-hedged P&L of the LSMC policy on ``N_test`` fresh paths.

    By default each contract is hedged until it expires (first day of its
    delivery period) and the exposure to the daily spot inside the delivery
    month is left unhedged, as with real monthly futures. With
    ``through_delivery=True`` the contract is a monthly average swap that
    keeps trading until the end of its month (balance-of-month hedge). Conditional deltas at each
    rebalance date: regression, on ``N_train`` independent paths, of the
    pathwise future exposure on the LSMC basis at the present state.

    Returns P&L samples (present value, per MMBtu of capacity): ``unhedged``,
    ``static`` (time-0 LSMC deltas held to expiry), ``intrinsic`` (static hedge
    of the intrinsic schedule, if ``intrinsic_delta`` is given), ``dynamic``;
    and the mean dynamic hedge gain, which must be ~0 (contract prices are
    martingales under the model)."""
    M, dt = phys["M"], phys["dt"]
    cod = contract_of_day(curve, phys["valuation_date"], M)
    K = len(curve.months)
    days_k = [np.flatnonzero(cod == k) for k in range(K)]
    hedged = [k for k in range(K) if len(days_k[k]) and days_k[k][0] > 0]
    expiry = {k: int(days_k[k][-1] + 1 if through_delivery else days_k[k][0]) for k in hedged}
    grid = sorted(set(range(0, M, rebalance_days)) | set(expiry.values()))

    tr = forward_exposure(phys, cont_coefs, N_train, np.random.default_rng(seed_train), fuel_in)
    te = forward_exposure(phys, cont_coefs, N_test, np.random.default_rng(seed_test), fuel_in)

    def exposure_after(fx, t, k):
        """Pathwise PV exposure to the price level of month k, days >= t."""
        d = days_k[k][days_k[k] >= t]
        return (fx["g"][d] * fx["S"][d]).sum(0)

    # contract prices on the paths at each grid date, until expiry included
    Fte = {(t, k): _contract_prices(phys, te["S"], t, days_k[k])
           for k in hedged for t in grid if t <= expiry[k]}
    F0 = {k: float(phys["F"][days_k[k]].mean()) for k in hedged}
    delta0 = {k: float(exposure_after(tr, 0, k).mean() / F0[k]) for k in hedged}

    gain_sta = sum(delta0[k] * (Fte[(expiry[k], k)] - F0[k]) for k in hedged)
    gain_int = None
    if intrinsic_delta is not None:
        gain_int = sum(intrinsic_delta[k] * (Fte[(expiry[k], k)] - F0[k]) for k in hedged)

    gain_dyn = np.zeros(N_test)
    for i, t in enumerate(grid[:-1]):
        t1 = grid[i + 1]
        live = [k for k in hedged if t1 <= expiry[k]]
        if not live:
            continue
        if t > 0:
            Phi_tr = phys["basis"](tr["S"][t], tr["c"][t], t * dt)
            Phi_te = phys["basis"](te["S"][t], te["c"][t], t * dt)
            A = Phi_tr.T @ Phi_tr + 1e-6 * np.eye(Phi_tr.shape[1])
        for k in live:
            if t == 0:
                d_te = delta0[k]
            else:
                y = exposure_after(tr, t, k) / _contract_prices(phys, tr["S"], t, days_k[k], True)[1]
                d_te = Phi_te @ np.linalg.solve(A, Phi_tr.T @ y)
            gain_dyn += d_te * (Fte[(t1, k)] - Fte[(t, k)])
    out = {"unhedged": te["pv"], "static": te["pv"] - gain_sta, "dynamic": te["pv"] - gain_dyn,
           "hedge_gain_mean": float(gain_dyn.mean()),
           "hedge_gain_se": float(gain_dyn.std(ddof=1) / math.sqrt(N_test)),
           "rebalance_dates": len(grid), "delta0": delta0}
    if gain_int is not None:
        out["intrinsic"] = te["pv"] - gain_int
    return out
