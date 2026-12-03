"""Physics of the thesis examples (Carmona & Ludkovski 2010), in the format
expected by :mod:`gas_storage.engine`.

- :func:`make_ex1`: Model 1, log-OU price, constant rates, storage cost,
  terminal penalty (reference case of the paper's Tables 3 and 4).
- :func:`make_ex2`: Model 2, seasonal mean-reverting price, inventory-dependent
  rates, gas losses.
- :func:`make_two_factor`: Model 3, two-factor price ``G = G1 * exp(G2)`` with a
  Poisson spike factor.

Units are the paper's toy units (e.g. ``G0 = 3``, ``C_max = 8``); rates are
per year.
"""
from __future__ import annotations

import numpy as np


def poly_basis_logg_c(g, c, deg):
    """Bivariate polynomial basis in ``(log g, c)`` of total degree ``deg``."""
    x = np.log(np.maximum(g, 1e-8)); y = np.asarray(c, float); cols = [np.ones_like(x)]
    for d in range(1, deg + 1):
        for i in range(d + 1):
            cols.append(x ** (d - i) * y ** i)
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Model 1 — log-OU price
# ---------------------------------------------------------------------------
BASE = {"kappa": 17.1, "theta": 3.0, "sigma": 1.33, "G0": 3.0, "C_max": 8.0, "C0": 4.0,
        "k_store": 0.1, "K_switch": 0.25, "r": 0.06, "T": 1.0}
"""Reference parameters of Carmona & Ludkovski (2010), Model 1 (rates set separately)."""

TABLE3 = [(0.06, 0.25, 9.35), (0.03, 0.125, 4.75), (0.12, 0.25, 12.33)]
"""Paper's Table 3: (a_in per day, a_out per day, reference value)."""

TABLE4 = {
    "C_max": [(6, 7.78), (8, 9.35), (10, 10.26), (12, 10.58)],
    "K_switch": [(0.01, 13.25), (0.1, 11.40), (0.25, 9.35), (0.5, 6.73)],
    "k_store": [(0.0, 9.77), (0.05, 9.56), (0.1, 9.35)],
}
"""Paper's Table 4: one-at-a-time sensitivities around the reference case."""


def set_degree(p, deg):
    p["_deg"] = deg
    return p


def ex1_params(a_in, a_out, deg=4, **overrides):
    """Model 1 parameters with daily rates ``a_in``/``a_out`` (converted to per year)."""
    return set_degree(dict(BASE, a_in=a_in * 365, a_out=a_out * 365, **overrides), deg)


def adaptive_M(ain, aout):
    """Number of time steps used in the thesis for given *daily* rates."""
    a = max(ain, aout) * 365
    return int(np.clip(a * 20 / 8, 200, 400) // 50 * 50)


def make_ex1(p):
    def simulate(M, N, rng):
        dt = p["T"] / M; G = np.empty((M + 1, N)); G[0] = np.log(p["G0"])
        decay = np.exp(-p["kappa"] * dt); lt = np.log(p["theta"])
        vol = p["sigma"] * np.sqrt((1 - decay ** 2) / (2 * p["kappa"]))
        Z = rng.standard_normal((M, N))
        for m in range(M):
            G[m + 1] = G[m] * decay + lt * (1 - decay) + vol * Z[m]
        return np.exp(G)

    def basis(g, c, t):
        return poly_basis_logg_c(g, c, p["_deg"])

    def terminal(g, c):
        return -2.0 * g * np.maximum(4.0 - c, 0.0)

    def step(r, g, c, dt):
        sc = p["k_store"] * c * dt
        if r == -1:
            rate = np.minimum(p["a_in"], (p["C_max"] - c) / dt)
            return -rate * g * dt - sc, np.clip(c + rate * dt, 0, p["C_max"])
        if r == 1:
            rate = np.minimum(p["a_out"], c / dt)
            return rate * g * dt - sc, np.clip(c - rate * dt, 0, p["C_max"])
        return -sc, np.asarray(c, float).copy()

    def invert(r, c_next, dt):
        if r == -1: return np.clip(c_next - p["a_in"] * dt, 0, p["C_max"])
        if r == 1: return np.clip(c_next + p["a_out"] * dt, 0, p["C_max"])
        return c_next.copy()

    return {"simulate": simulate, "basis": basis, "terminal": terminal, "step": step,
            "invert": invert, "C_max": p["C_max"], "C0": p["C0"], "r": p["r"], "T": p["T"],
            "K_switch": p["K_switch"], "regime0": 0, "price0": p["G0"]}


# ---------------------------------------------------------------------------
# Model 2 — seasonal storage
# ---------------------------------------------------------------------------
P2 = {"a_mr": 4.0, "season_amp": 1.0, "season_base": 6.0, "season_freq": 4.0 * np.pi,
      "sigma": 0.5, "G0": 6.0, "C_max": 2.0, "C0": 1.0, "gas_loss": 0.0017 * 365.0,
      "r": 0.10, "T": 1.0, "_deg": 4}


def _rin(c):
    return 0.0632 * 365.0 * np.sqrt(np.maximum(1.0 / (c + 0.5) - 1.0 / 2.5, 0.0))


def _rout(c):
    return 0.177 * 365.0 * np.sqrt(np.maximum(c, 0.0))


def make_ex2(p):
    def simulate(M, N, rng):
        dt = p["T"] / M; sq = np.sqrt(dt); G = np.empty((M + 1, N)); G[0] = p["G0"]
        a, sig = p["a_mr"], p["sigma"]
        for m in range(M):
            t = m * dt; th = p["season_base"] + p["season_amp"] * np.sin(p["season_freq"] * t)
            dW = rng.standard_normal(N) * sq; g = G[m]
            G[m + 1] = np.maximum(g + a * (th - g) * dt + sig * g * dW + 0.5 * sig * sig * g * (dW * dW - dt), 1e-6)
        return G

    def basis(g, c, t):
        return poly_basis_logg_c(g, c, p["_deg"])

    def terminal(g, c):
        return np.zeros_like(np.asarray(g, float))

    def step(r, g, c, dt):
        if r == -1:
            rate = np.maximum(np.minimum(_rin(c), (p["C_max"] - c) / dt), 0.0)
            return -(rate + p["gas_loss"]) * g * dt, np.clip(c + rate * dt, 0, p["C_max"])
        if r == 1:
            rate = np.maximum(np.minimum(_rout(c), c / dt), 0.0)
            return rate * g * dt, np.clip(c - rate * dt, 0, p["C_max"])
        return np.zeros_like(g), np.asarray(c, float).copy()

    def invert(r, c_next, dt, it=6):
        if r == 0: return c_next.copy()
        c = c_next.copy()
        for _ in range(it):
            c = c_next - _rin(c) * dt if r == -1 else c_next + _rout(c) * dt
        return np.clip(c, 0, p["C_max"])

    return {"simulate": simulate, "basis": basis, "terminal": terminal, "step": step,
            "invert": invert, "C_max": p["C_max"], "C0": p["C0"], "r": p["r"], "T": p["T"],
            "K_switch": 0.0, "regime0": 0, "price0": p["G0"]}


# ---------------------------------------------------------------------------
# Model 3 — two-factor price with jumps
# ---------------------------------------------------------------------------
PARAMS3 = {
    "a1": 4.0, "g1_mr_level_log": np.log(6.0), "sig1": 0.5, "G1_0": 6.0,
    "a2": 26.0, "lam": 12.0, "mu_J": 0.02, "sig_J": 0.1, "G2_0": 0.0,
    "C_max": 2.0, "C0": 1.0, "gas_loss": 0.0017 * 365.0, "r": 0.06, "T": 2.0,
}
CFG3 = {"M": 300, "N": 6000, "N_eval": 20000, "n_grid": 40, "degree": 3, "ridge": 1e-4}


def make_basis3(degree):
    def basis(g1, g2, c):
        x = np.log(np.maximum(np.asarray(g1, float), 1e-8))
        z = np.asarray(g2, float); y = np.asarray(c, float)
        cols = [np.ones_like(x)]
        for d in range(1, degree + 1):
            for i in range(d + 1):
                cols.append(x ** (d - i) * y ** i)
        cols += [z, z * z, z * x, z * y, z * x * y]
        return np.column_stack(cols)
    return basis


def total_price(g1, g2):
    return g1 * np.exp(g2)


def simulate_two_factor(M, N, params, rng):
    """Returns ``(G1, G2)``, each of shape ``(M+1, N)``."""
    dt = params["T"] / M; sq = np.sqrt(dt)
    G1 = np.empty((M + 1, N)); G2 = np.empty((M + 1, N))
    G1[0] = params["G1_0"]; G2[0] = params["G2_0"]
    a1, sig1 = params["a1"], params["sig1"]; a2, lam = params["a2"], params["lam"]
    muJ, sigJ = params["mu_J"], params["sig_J"]; comp = lam * muJ * dt; decay2 = np.exp(-a2 * dt)
    for m in range(M):
        g1 = G1[m]; dW = rng.standard_normal(N) * sq
        drift1 = a1 * (params["g1_mr_level_log"] - np.log(np.maximum(g1, 1e-8))) * g1 * dt
        milstein = 0.5 * sig1 * sig1 * g1 * (dW * dW - dt)
        G1[m + 1] = np.maximum(g1 + drift1 + sig1 * g1 * dW + milstein, 1e-6)
        n_jumps = rng.poisson(lam * dt, N)
        jump_sum = np.where(n_jumps > 0, rng.normal(muJ, sigJ, N) * n_jumps, 0.0)
        G2[m + 1] = G2[m] * decay2 + jump_sum - comp
    return G1, G2


def make_two_factor(params, degree=3):
    """Model 3. The factor state is ``x = (g1, g2)`` stacked on axis -2."""
    b3 = make_basis3(degree)

    def simulate(M, N, rng):
        G1, G2 = simulate_two_factor(M, N, params, rng)
        return np.stack([G1, G2], axis=1)  # (M+1, 2, N)

    def basis(x, c, t):
        return b3(x[0], x[1], c)

    def terminal(x, c):
        return np.zeros_like(np.asarray(x[0], float))

    def step(r, x, c, dt):
        g = total_price(x[0], x[1])
        if r == -1:
            rate = np.maximum(np.minimum(_rin(c), (params["C_max"] - c) / dt), 0.0)
            cf = -rate * (g + params["gas_loss"]) * dt
            return cf, np.clip(c + rate * dt, 0.0, params["C_max"])
        if r == 1:
            rate = np.maximum(np.minimum(_rout(c), c / dt), 0.0)
            return rate * g * dt, np.clip(c - rate * dt, 0.0, params["C_max"])
        return np.zeros_like(np.asarray(g, float)), np.asarray(c, float).copy()

    return {"simulate": simulate, "basis": basis, "terminal": terminal, "step": step,
            "invert": None, "C_max": params["C_max"], "C0": params["C0"], "r": params["r"],
            "T": params["T"], "K_switch": 0.0, "regime0": 0,
            "price0": (params["G1_0"], params["G2_0"])}
