"""Decoupled bivariate LSMC (BLSM) engine for three-regime optimal switching.

The engine is model-agnostic: everything specific to a storage facility or a
price model lives in a *physics* dict (see :mod:`gas_storage.models`) with keys

``simulate(M, N, rng) -> X``
    Price-factor paths. Shape ``(M+1, N)`` for a one-factor model or
    ``(M+1, d, N)`` for a ``d``-factor model. Paths are always the last axis.
``basis(x, c, t) -> Phi``
    Regression basis, shape ``(n, p)``, for factor state ``x`` (last axis = n),
    inventory ``c`` (n,) and time ``t``.
``step(j, x, c, dt) -> (cash_flow, c_next)``
    One step of regime ``j`` in ``{-1, 0, 1}`` (inject / store / withdraw).
``terminal(x, c)``
    Terminal value.
``invert(j, c_next, dt)``
    Inverse inventory dynamics (only needed for the ``use_quasi`` scheme).
plus scalars ``C_max, C0, r, T, K_switch, regime0`` and ``price0``
(initial factor state, scalar or length-``d`` sequence).

No look-ahead by construction: the backward pass only regresses the pure
continuation value ``E[V_{m+1} | F_m]`` (discounted) on the basis evaluated at
the *present* state; the forward pass re-simulates independent paths and takes
each decision from those coefficients at the present state only.

The arithmetic is kept identical to the thesis notebooks so that, for the same
seeds, the package reproduces their numbers bit for bit (see
``tests/test_reproduce_notebooks.py``).
"""
from __future__ import annotations

import numpy as np

REG = (-1, 0, 1)
REGIME_NAMES = {-1: "inject", 0: "store", 1: "withdraw"}


def _repeat(x, k):
    """Repeat each path ``k`` times along the path axis (last axis)."""
    return np.repeat(x, k, axis=-1)


def _step(phys, j, x, c, dt, m):
    """Call the model's step; time-dependent models (``phys['step_uses_m']``)
    also receive the step index ``m`` (e.g. an injection window)."""
    if phys.get("step_uses_m"):
        return phys["step"](j, x, c, dt, m)
    return phys["step"](j, x, c, dt)


def train_backward(phys, cfg, rng, use_quasi=False, X=None):
    """Backward pass. Returns ``cont_coefs[j][m]``: coefficients of the
    discounted continuation ``E[V_{m+1} | F_m]`` in regime ``j``, regressed on
    the basis evaluated at the present state ``(x_m, c)``.

    ``cfg`` keys: ``M`` (time steps), ``N`` (paths), ``n_grid`` (inventory
    grid size), ``ridge``. Pass pre-simulated paths in ``X`` to skip the
    simulation (``rng`` is then only used by ``use_quasi``).
    """
    M, N, ng = cfg["M"], cfg["N"], cfg["n_grid"]
    dt = phys["T"] / M
    disc = np.exp(-phys["r"] * dt)
    G = phys["simulate"](M, N, rng) if X is None else X
    cg = np.linspace(0, phys["C_max"], ng)
    if use_quasi:
        Cq = {i: np.empty((M + 1, N)) for i in REG}
        for i in REG:
            Cq[i][M] = rng.uniform(0, phys["C_max"], N)
    coefs = {i: [None] * M for i in REG}       # Snell envelope (internal)
    cont_coefs = {i: [None] * M for i in REG}  # pure continuation (output)
    for m in range(M - 1, -1, -1):
        gG = _repeat(G[m], ng)
        cG = np.tile(cg, N)
        gnG = _repeat(G[m + 1], ng)
        if use_quasi:
            for i in REG:
                Cq[i][m] = phys["invert"](i, Cq[i][m + 1], dt)
            g_all = np.concatenate([gG] + [G[m]] * 3, axis=-1)
            c_all = np.concatenate([cG] + [Cq[i][m] for i in REG])
            gn_all = np.concatenate([gnG] + [G[m + 1]] * 3, axis=-1)
        else:
            g_all, c_all, gn_all = gG, cG, gnG
        Phi = phys["basis"](g_all, c_all, m * dt)
        A = Phi.T @ Phi + cfg["ridge"] * np.eye(Phi.shape[1])
        # (1) pure continuation: FUTURE value regressed on the PRESENT basis
        for j in REG:
            if m == M - 1:
                V_next = phys["terminal"](gn_all, c_all)
            else:
                V_next = phys["basis"](gn_all, c_all, (m + 1) * dt) @ coefs[j][m + 1]
            cont_coefs[j][m] = np.linalg.solve(A, Phi.T @ (disc * V_next))
        # (2) Snell envelope, only used to propagate the recursion.
        #     cf_j and cont_j do not depend on the current regime i: compute once.
        cf_j, cont_j = {}, {}
        for j in REG:
            cf, cn = _step(phys, j, g_all, c_all, dt, m)
            cf_j[j] = cf
            cont_j[j] = phys["basis"](g_all, cn, m * dt) @ cont_coefs[j][m]
        for i in REG:
            best = None
            for j in REG:
                sw = phys["K_switch"] if i != j else 0.0
                q = cf_j[j] - sw + cont_j[j]
                best = q if best is None else np.maximum(best, q)
            coefs[i][m] = np.linalg.solve(A, Phi.T @ best)
    return cont_coefs


def value_forward(phys, cont_coefs, cfg, rng, record=False, X=None,
                  C0=None, regime0=None, return_steps=False):
    """Out-of-sample forward pass on ``cfg['N_eval']`` fresh paths.

    The decision at step ``m`` reads ``cont_coefs[j][m]`` at the present state
    (never ``m+1``). Returns the discounted pathwise P&L (array of length
    ``N_eval``); its mean is the BLSM-forward value (a lower bound).

    ``record=True`` also returns the visited states (before each decision);
    ``return_steps=True`` also returns the discounted cash flow of each step
    (shape ``(M, N_eval)``, terminal value excluded).
    """
    M, N = cfg["M"], cfg["N_eval"]
    dt = phys["T"] / M
    disc = np.exp(-phys["r"] * dt)
    G = phys["simulate"](M, N, rng) if X is None else X
    c = np.full(N, phys["C0"] if C0 is None else C0, dtype=float)
    regime = np.full(N, phys["regime0"] if regime0 is None else regime0)
    pv = np.zeros(N)
    df = 1.0
    reg_arr = np.array(REG)
    idx = np.arange(N)
    if record:
        rec_g = np.empty((M,) + G[0].shape)
        rec_c = np.empty((M, N))
        rec_r = np.empty((M, N))
    if return_steps:
        steps = np.empty((M, N))
    for m in range(M):
        qs = np.empty((3, N)); cfs = np.empty((3, N)); cns = np.empty((3, N))
        for k, j in enumerate(REG):
            cf, cn = _step(phys, j, G[m], c, dt, m)
            expected_cont = phys["basis"](G[m], cn, m * dt) @ cont_coefs[j][m]
            sw = np.where(regime == j, 0.0, phys["K_switch"])
            qs[k] = cf - sw + expected_cont
            cfs[k] = cf - sw
            cns[k] = cn
        b = qs.argmax(0)
        if record:
            rec_g[m] = G[m]; rec_c[m] = c; rec_r[m] = regime
        step_cf = df * cfs[b, idx]
        if return_steps:
            steps[m] = step_cf
        pv += step_cf
        c = cns[b, idx]
        regime = reg_arr[b]
        df *= disc
    pv += df * phys["terminal"](G[M], c)
    out = [pv]
    if record:
        out.append({"g": rec_g, "c": rec_c, "regime": rec_r})
    if return_steps:
        out.append(steps)
    return out[0] if len(out) == 1 else tuple(out)


def _initial_state(phys):
    x0 = np.asarray(phys["price0"], float)
    return x0.reshape(-1, 1) if x0.ndim else np.array([float(x0)])


def q_values(phys, cont_coefs, m, x, c, regime, dt):
    """Action values ``q_j = cash_flow_j - switch_cost + continuation_j`` at
    step ``m`` for states ``(x, c)`` currently in ``regime``. Shape (3, n)."""
    qs = []
    for j in REG:
        cf, cn = _step(phys, j, x, c, dt, m)
        sw = np.where(np.asarray(regime) == j, 0.0, phys["K_switch"])
        qs.append(cf - sw + phys["basis"](x, cn, m * dt) @ cont_coefs[j][m])
    return np.array(qs)


def decide(phys, cont_coefs, m, x, c, regime=0, dt=None):
    """Optimal regime (in ``{-1, 0, 1}``) at step ``m`` for states ``(x, c)``."""
    if dt is None:
        dt = phys["T"] / len(cont_coefs[-1])
    return np.array(REG)[q_values(phys, cont_coefs, m, x, c, regime, dt).argmax(0)]


def value_tvr(phys, cont_coefs):
    """Point (in-sample) value at the initial state: max over actions."""
    g0 = _initial_state(phys)
    c0 = np.array([phys["C0"]])
    i_0 = phys["regime0"]
    dt = phys["T"] / len(cont_coefs[-1])
    best = -np.inf
    for j in REG:
        cf, cn = _step(phys, j, g0, c0, dt, 0)
        sw = phys["K_switch"] if i_0 != j else 0.0
        cont = phys["basis"](g0, cn, 0.0) @ cont_coefs[j][0]
        q = (cf - sw + cont)[0]
        if q > best:
            best = q
    return float(best)


def stats(pv):
    """(mean, sample std, 95% half-width) of a pathwise P&L sample."""
    m = pv.mean()
    sd = pv.std(ddof=1)
    return m, sd, 1.96 * sd / np.sqrt(len(pv))


def price(phys, cfg, seed_backward=83, seed_forward=84, use_quasi=False):
    """Convenience wrapper: backward + forward with fixed seeds.

    Returns a dict with ``value``, ``std``, ``ci95``, ``tvr`` and the
    coefficients."""
    cc = train_backward(phys, cfg, np.random.default_rng(seed_backward), use_quasi=use_quasi)
    pv = value_forward(phys, cc, cfg, np.random.default_rng(seed_forward))
    m, sd, ic = stats(pv)
    return {"value": float(m), "std": float(sd), "ci95": float(ic),
            "tvr": value_tvr(phys, cc), "cont_coefs": cc, "pv": pv}
