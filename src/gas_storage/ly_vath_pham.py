"""Two-regime switching benchmark with a closed-form solution
(Ly Vath & Pham 2007, Theorem 4.1, case 2b) and the backward Monte-Carlo
regression scheme used to validate it (notebook 01).

Price: regime-dependent GBM ``dX = b_i X dt + sigma_i X dW``; identical payoffs
``f(x) = x**gamma``; switching costs ``g[i][j]``; infinite horizon, approximated
numerically by a long finite horizon ``T`` (truncation ~ ``exp(-r T)``).
"""
from __future__ import annotations

import numpy as np

NREG = 2

PARAMS = {
    "b": [0.00, 0.05],
    "sigma": [0.30, 0.20],
    "r": 0.15,
    "gamma": 0.5,
    "g": [[0.0, 1.0], [1.0, 0.0]],
}
"""Parameters of notebook 01."""


def make_basis_logX(degree):
    def basis(x):
        lx = np.log(np.asarray(x, float))
        return np.vander(lx, N=degree + 1, increasing=True)
    return basis


CFG = {"T_horizon": 60.0, "M": 6000, "N": 40_000, "basis": make_basis_logX(4)}
"""Configuration of notebook 01 (heavy: about a minute per price)."""


def roots_m(b_i, s_i, r):
    a = b_i / s_i ** 2 - 0.5
    d = np.sqrt(a ** 2 + 2 * r / s_i ** 2)
    return -a + d, -a - d


def K_coef(b_i, s_i, r, gamma):
    return 1.0 / (r - b_i * gamma + 0.5 * s_i ** 2 * gamma * (1 - gamma))


def closed_form(params=PARAMS):
    """Returns ``(x_star, A, v)`` where ``v[i](x)`` is the exact value in regime i."""
    b, sigma, r, gamma, g = (params[k] for k in ("b", "sigma", "r", "gamma", "g"))
    mp = [roots_m(b[i], sigma[i], r)[0] for i in range(NREG)]
    K = [K_coef(b[i], sigma[i], r, gamma) for i in range(NREG)]
    i, j = (0, 1) if K[1] > K[0] else (1, 0)
    if not (r > max(b) and g[i][j] > 0 and g[j][i] >= 0):
        raise ValueError("Parameters are not in case 2)b) of Ly Vath & Pham.")
    Ki, Kj, mpi, gij = K[i], K[j], mp[i], g[i][j]
    x_star = (mpi / (mpi - gamma) * gij / (Kj - Ki)) ** (1 / gamma)
    A = (Kj - Ki) * gamma / mpi * x_star ** (gamma - mpi)

    def v_strong(x):
        return Kj * np.asarray(x, float) ** gamma

    def v_weak(x):
        x = np.asarray(x, float)
        return np.where(x < x_star, A * x ** mpi + Ki * x ** gamma, Kj * x ** gamma - gij)

    return x_star, A, {i: v_weak, j: v_strong}


def simulate_all_regimes(X0, M, N, dt, b, sigma, rng):
    """GBM paths per regime with common shocks, shape ``(NREG, M+1, N)``."""
    Z = rng.standard_normal((M, N))
    X = np.empty((NREG, M + 1, N))
    for i in range(NREG):
        drift = (b[i] - 0.5 * sigma[i] ** 2) * dt
        vol = sigma[i] * np.sqrt(dt)
        X[i, 0] = X0
        for m in range(M):
            X[i, m + 1] = X[i, m] * np.exp(drift + vol * Z[m])
    return X


def run_switching(X0, cfg=CFG, params=PARAMS, rng=None):
    """Backward Monte-Carlo regression. Returns ``V^i(0, X0)`` for each regime."""
    rng = np.random.default_rng(1) if rng is None else rng
    T, M, N = cfg["T_horizon"], cfg["M"], cfg["N"]
    dt = T / M
    disc = np.exp(-params["r"] * dt)
    basis = cfg["basis"]
    g = params["g"]
    X = simulate_all_regimes(X0, M, N, dt, params["b"], params["sigma"], rng)

    def fit(x, y):
        c, *_ = np.linalg.lstsq(basis(x), y, rcond=None)
        return c

    def evalc(c, x):
        return basis(x) @ c

    Y = np.zeros((NREG, N))
    for m in range(M - 1, -1, -1):
        # one fit per regime (the notebook fitted the same regression twice)
        coef_V = [fit(X[j, m], Y[j]) for j in range(NREG)]
        cont_stay = [evalc(coef_V[j], X[j, m]) for j in range(NREG)]
        lo = [X[j, m].min() for j in range(NREG)]
        hi = [X[j, m].max() for j in range(NREG)]
        Y_new = np.empty((NREG, N))
        for i in range(NREG):
            x_cur = X[i, m]
            cand = []
            for j in range(NREG):
                if j == i:
                    cand.append((x_cur ** params["gamma"]) * dt + disc * cont_stay[i])
                else:
                    x_eval = np.clip(x_cur, lo[j], hi[j])
                    cand.append(-g[i][j] + evalc(coef_V[j], x_eval))
            Y_new[i] = np.stack(cand).max(axis=0)
        Y = Y_new
    return Y.mean(axis=1)
