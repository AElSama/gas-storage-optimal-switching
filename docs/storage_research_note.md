---
title: "Valuing and hedging a seasonal gas storage facility"
subtitle: "Optimal switching, decoupled least-squares Monte Carlo, intrinsic vs extrinsic value and monthly deltas, on the EIA Henry Hub outlook"
author: "Abderrahman El Samalouty · github.com/AElSama"
date: "Research note · valuation date 2026-12-03"
---

**Summary.** A storage cycle (April to December 2027, normalised capacity), valued on the monthly Henry
Hub path of the EIA *Short-Term Energy Outlook*, is worth **1.09 $/MMBtu of capacity**: **0.90 intrinsic**
(the best static plan on the monthly path) and **0.19 extrinsic** (18%, the value of trading spot mean
reversion). The engine is an optimal switching solver checked against problems with known answers
before any market input; on this curve the check failed with the default basis and passed only after
refining it. Deltas by month turn the value into a hedgeable book; in the model, monthly contracts
leave a risk floor of about 0.23 $/MMBtu that only hedging inside the delivery month reduces.
Code, tests and every number: [github.com/AElSama/gas-storage-optimal-switching](https://github.com/AElSama/gas-storage-optimal-switching) (`docs/`).
*Analysis, not investment advice.*

## 1. Problem and data

The holder of a storage facility chooses, every day, one of three regimes: inject ($j=-1$), store ($j=0$)
or withdraw ($j=+1$), under rate and capacity constraints on the inventory $C_t \in [0,1]$. With spot
price $S_t$, the value is the optimal switching problem

$$
V(t,s,c) \;=\; \sup_{(j_u)} \; \mathbb{E}\Big[\int_t^T e^{-r(u-t)}\,\psi_{j_u}(S_u,C_u)\,du \;-\; \sum \text{switching costs}\Big],
$$

with $\psi_{-1} = -(1+\phi)\,a_{\text{in}}\,S - k_{\text{in}}$, $\psi_{+1} = a_{\text{out}}\,S - k_{\text{out}}$,
$\psi_0 = 0$ (fuel $\phi = 1\%$, costs 0.02 $/MMBtu each way, $r = 4\%$). The facility fills in 120 days,
empties in 60 days, starts empty on 2027-04-01 and must be empty on 2028-01-01.

**Curve.** The monthly Henry Hub path is the EIA STEO forecast (November 2026 edition, public domain),
which ends in December 2027, hence the April to December cycle. It is a **forecast, not a tradable
forward curve**: the "intrinsic" value below is the value of the best static plan on that path, not
an amount lockable today, and the deltas are sensitivities to the monthly price level. Exchange
settlement prices are deliberately not used in this public note.

**Price model.** One mean-reverting factor centred on the curve,
$S_t = F(0,t)\,\exp\!\big(Y_t - \tfrac12 v(t)\big)$, $dY_t = -\kappa Y_t\,dt + \sigma\,dW_t$, so that
$\mathbb{E}[S_t] = F(0,t)$. With $\sigma \to 0$ the problem collapses to the intrinsic value, solved
exactly by dynamic programming on the curve.

## 2. Method: decoupled bivariate LSMC

The state is two-dimensional (price factor, inventory). The **backward pass** regresses only the
discounted continuation value $\mathbb{E}[V_{m+1}\mid\mathcal{F}_m]$ on a tensor basis (cubic polynomials in
$Y$ times piecewise-linear hat functions in inventory), on a fixed inventory grid, with daily steps.
The **forward pass** re-simulates *independent* paths and takes each decision from those coefficients
at the current state only. Decisions are adapted to the filtration (no look-ahead), and the forward
estimator is a **lower bound** of the price, in the spirit of Longstaff and Schwartz (2001) and Carmona
and Ludkovski (2010).

## 3. Validation (desk rule: no valuation without a known-solution check)

| Benchmark | Known answer | Result |
|---|---|---|
| Two-regime switching, Ly Vath & Pham (2007) | closed form | error < 0.5% over the price range |
| Carmona & Ludkovski (2010), Model 1 reference case | 9.35 | 9.29 ± 0.06 (−0.7%) |
| Intrinsic DP on a two-month curve | $b - a(1+\phi)$ − costs | exact to 1e-9 |
| LSMC with $\sigma \to 0$ on this curve, 13 inventory nodes | intrinsic DP 0.8970 | 0.8026 (**−10.5%, fails**) |
| Same, 61 inventory nodes | intrinsic DP 0.8970 | 0.8968 (−0.02%, passes) |

The last two lines are the instructive part. Here the withdrawal window (60 days) exactly fills
November and December, the last two months: any delay strands gas worth zero at maturity. A coarse
inventory basis cannot represent that hard constraint and the policy withdraws too late. Since the
check runs before every market valuation, the coarse basis was rejected and every number below uses
61 nodes.

## 4. Calibration: why the robust σ matters

$\kappa$ and $\sigma$ are fitted on three years of daily Henry Hub spot (EIA, 748 days). The raw
estimator gives $\sigma = 2.06$; but **1% of the days carry 64% of the variance of daily returns**:
the winter spikes. A Gaussian OU fitted naively turns them into a permanent volatility and multiplies
the extrinsic value by about 5. The robust (winsorised) estimator retains $\kappa = 13.0$/yr (half-life
13 business days) and $\sigma = 0.78$. Spikes are left out on purpose; they belong in a jump factor
(Model 3 in the repository), which makes this valuation conservative. $\kappa$ is poorly identified
on spot (5 to 30/yr depending on the window), so the extrinsic value is reported as a grid:

![Extrinsic value ($/MMBtu) across κ and σ (N = 500). The retained case is outlined; the σ = 2.06 column shows what the spikes would do.](figures/note_sensitivity.png){width=60%}

## 5. Result: intrinsic vs extrinsic

| $/MMBtu of capacity | Value | For 1 bcf (1,000,000 MMBtu) |
|---|---|---|
| Intrinsic (exact DP) | 0.897 | $0.90m |
| Extrinsic (total − intrinsic) | 0.191 | $0.19m |
| **Total (LSMC forward, ± 95% CI)** | **1.088 ± 0.007** | **$1.09m** |

The intrinsic plan injects about 25% of capacity per month from April to July and withdraws in
November and December. Over N = 500 to 2,000 backward paths and three seed pairs, the total stays
between 1.088 and 1.101 and the extrinsic value between 0.191 and 0.204: the seed spread (±0.01) is
larger than the forward confidence interval and is the honest error bar.

## 6. From value to a hedgeable book: deltas by month

The delta of month $k$ is the change in present value for +1 $/MMBtu on that month. For the intrinsic
value it is exact: a max of functions linear in the curve, so the delta is the discounted net volume of
the optimal schedule. For the LSMC value it is pathwise: $\partial S_m/\partial F_k = S_m/F_k$ on every day
of month $k$, and re-optimising after a bump has no first-order effect (envelope theorem). A full
revaluation (±2% bump, retrained, same seeds) gives −0.218 vs −0.221 pathwise (April) and +0.335 vs
+0.323 (November).

![Deltas by month, MMBtu per MMBtu of capacity (negative: buy, injection; positive: sell, withdrawal).](figures/note_deltas.png){width=82%}

With volatility, July injection mostly disappears and about 0.2 of the withdrawal is spread away from
November and December: the facility trades spot mean reversion, so **the intrinsic hedge is not the
right hedge**.

**Hedging backtest.** Conditional deltas regressed on 2,000 independent training paths, P&L measured on
4,000 fresh paths (mean ≈ 1.09 in every case; mean hedge gain within one standard error of zero, as a
martingale should be):

![Standard deviation of the discounted P&L by hedge, $/MMBtu of capacity.](figures/note_hedge.png){width=78%}

With monthly contracts that expire before delivery, about **0.23** remains whatever the hedge: it is
spot risk *inside* the delivery month (a 13-day half-life is invisible to a monthly contract), which
is where the extrinsic value is earned. Hedging each month until its end (balance-of-month or daily
products) brings the dispersion from 0.36 to **0.12**, a reduction of two thirds. Rebalancing daily
instead of weekly adds almost nothing.

## 7. Limits, stated plainly

- **Forecast, not forward.** The STEO path is EIA's expected spot, not a price at which the plan can
  be locked; on a tradable curve the level, and the split, would differ.
- **The hedging result is in-model.** Paths come from the same OU model that produced the deltas; with
  spikes, a moving curve or a second factor the residual will be larger. Read 0.12 as a lower bound.
- **Basis dependence.** The σ → 0 check shows that a 10% error can hide in the inventory basis when the
  constraint binds at maturity; deltas should be read to about ±0.02 (full revaluation agrees to 0.012).
- **One factor on spot**: long-dated volatility is under-represented ($\sigma e^{-\kappa T}$); no jump
  factor, no ratchets, bid/ask or financing cost. The forward LSMC is a lower bound.

**Next steps:** jumps or a second factor in the market model, gamma and vega, an adaptive inventory
basis, and an out-of-model hedge backtest on historical data.

## References

- Carmona, R. and Ludkovski, M. (2010). Valuation of energy storage: an optimal switching approach. *Quantitative Finance* 10(4).
- Ly Vath, V. and Pham, H. (2007). Explicit solution to an optimal switching problem in the two-regime case. *SIAM J. Control Optim.*
- Longstaff, F. and Schwartz, E. (2001). Valuing American options by simulation. *Review of Financial Studies* 14(1).
- Djehiche, B., Hamadène, S. and Popier, A. (2009). A finite horizon optimal multiple switching problem. *SIAM J. Control Optim.* 48(4).

*Data: U.S. Energy Information Administration, Short-Term Energy Outlook (November 2026, series
NGHHUUS) and Henry Hub daily spot; public domain. Reproduce with `docs/steo_run.py`; results in
`docs/steo_results.json`. Based on the author's thesis, DU Financial Engineering 2025–2026 (Sorbonne
Université – École Polytechnique), supervised by Idris Kharroubi.*
