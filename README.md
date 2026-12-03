# Gas storage valuation by optimal switching — decoupled Bivariate LSMC

Numerical valuation of a natural gas storage facility as a three-regime **optimal switching** problem
(inject / store / withdraw), solved by Monte Carlo regression (**Bivariate Least-Squares Monte Carlo**, BLSM)
on the state (gas price, inventory).

> Master's thesis, **DU Financial Engineering 2025–2026** (Sorbonne Université – École Polytechnique, El Karoui programme),
> supervised by **Idris Kharroubi**. Full report (French): [`report/memoire_switching_optimal_FR.pdf`](report/memoire_switching_optimal_FR.pdf)

**Key idea — no look-ahead by construction.** The *backward* pass only regresses the pure continuation value
E[V(t+Δt) | F(t)]. A separate *forward* pass re-simulates independent paths and takes each decision from those
coefficients **at the current price only**. Controls are therefore adapted to the filtration, and the forward
(pathwise) estimator is a clean lower bound of the price.

![Decision regions](figures/decision_regions.png)

*Optimal decision in the (price, inventory) plane, 6 and 3 months before maturity: inject at low prices (red),
store (black), withdraw at high prices (blue).*

---

## Results

### 1. Validation against a closed-form solution (no inventory)

Before adding inventory, the switching scheme is checked on the two-regime problem of **Ly Vath & Pham (2007)**,
which has an explicit solution (regime-dependent GBM, payoff x^γ).

| X₀ | 0.30 | 0.93 | 1.56 | 2.19 | 2.50 |
|---|---|---|---|---|---|
| Relative error, weak regime | 0.43% | 0.25% | 0.24% | 0.24% | 0.24% |
| Relative error, strong regime | 0.20% | 0.20% | 0.20% | 0.20% | 0.20% |

Error below **0.5%** across the price range. Convergence in N follows the Monte Carlo O(N^-1/2) rate down to a
discretisation floor, and the finite-horizon truncation becomes negligible for T ≳ 5/r.

![Validation](figures/validation_ly_vath_pham.png)

### 2. Reproduction of Carmona & Ludkovski (2010) — Model 1, log-OU price

Three estimators share the same backward pass, compared on the reference case (G₀ = 3, C₀ = 4, T = 1):

| Method | V₀ | IC95 | Gap vs reference BLSM (9.35) |
|---|---|---|---|
| Point estimator (TViR-type) | 9.219 | 0.057 | −1.4% |
| **BLSM-forward (pathwise)** | **9.287** | 0.056 | **−0.7%** |
| BLSM-quasi | 9.293 | 0.054 | −0.6% |

Reference values in the paper range from 9.32 (coarse finite differences) to 9.86 (MITvR): there is no single
"true" value, and all three estimators here sit below MITvR, as expected for a Longstaff–Schwartz lower bound.

Across injection / withdrawal rates (paper's Table 3):

| a_in | a_out | Target | BLSM-forward | Error |
|---|---|---|---|---|
| 0.06 | 0.25 | 9.35 | 9.29 ± 0.09 | 0.6% |
| 0.03 | 0.125 | 4.75 | 4.47 ± 0.06 | 5.9% |
| 0.12 | 0.25 | 12.33 | 12.60 ± 0.11 | 2.2% |

The low-rate case is the hardest: value builds up over long windows, giving the value function a strong
curvature in inventory that a moderate-degree basis only partly captures (the estimate rises monotonically
with the basis degree, a truncation bias — see the notebook annex).

**Engineering sensitivities** (paper's Table 4) reproduce the expected monotonicities: value increases with
capacity (and saturates), and decreases with switching cost and storage cost.

![Convergence](figures/convergence_N.png)

*Estimate vs number of backward paths: rises at small N, plateaus from N ≈ 200, below the Carmona target.*

### 3. Flexibility premium

The gap between the value function V = maxⱼ(cash-flowⱼ + continuationⱼ) and the continuation value measures
the value of being able to switch. It is minimal at a state-dependent **indifference price** g\*
(3.85 / 3.54 / 3.24 for an empty / half-full / full tank) and grows towards extreme prices.

![Flexibility premium](figures/flexibility_premium.png)

### 4. Seasonal storage — Model 2

Mean-reverting price around a seasonal level θ(t) = θ₀ + A sin(ωt), inventory-dependent injection and
withdrawal rates, gas losses. The optimal policy follows the seasonal phase — inject on the rising phase,
withdraw on the falling phase, hold at the peak — obtained without any look-ahead.

![Seasonal policy](figures/seasonal_policy.png)

### 5. Two-factor price with jumps — Model 3

Price G = G₁·exp(G₂): a mean-reverting background factor and a Poisson spike factor. Only the price dynamics
change; the switching engine is unchanged. Value increases with the jump intensity, since every spike is a
selling opportunity a one-factor model cannot capture:

| Jump intensity λ | 6 | 12 | 24 |
|---|---|---|---|
| V₀ (± IC95) | 9.06 ± 0.03 | 9.93 ± 0.04 | 11.68 ± 0.04 |

![Multi-factor value surface](figures/multifactor_value_surface.png)

### 6. Risk profile of the optimal policy

Distribution of the realised P&L per path at the optimum (Model 1): mean 9.17 (= V₀), standard deviation 4.21,
5%–95% interval [2.2, 16.1], 1.6% of losing scenarios.

![P&L distribution](figures/pnl_distribution.png)

---

## Quick start (notebook, Colab or Jupyter)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AElSama/gas-storage-optimal-switching/blob/main/notebooks/00_demarrage.ipynb)

```python
!pip install -q git+https://github.com/AElSama/gas-storage-optimal-switching
import gas_storage as gs

gs.carmona_check()                                   # known-solution check first: 9.35 in the paper
curve = gs.hh_curve("2027-01", 15)                   # Henry Hub futures strip (public data)
out = gs.value_split(curve, gs.Facility(), curve.as_of, gs.d("2027-04-01"), gs.d("2028-04-01"),
                     kappa=13.0, sigma=0.78)
out["intrinsic"], out["extrinsic"], out["total"]
```

See [`notebooks/00_demarrage.ipynb`](notebooks/00_demarrage.ipynb).

## Repository

| Path | Content |
|---|---|
| [`src/gas_storage/engine.py`](src/gas_storage/engine.py) | Decoupled BLSM engine (backward / forward / point value), model-agnostic |
| [`src/gas_storage/models.py`](src/gas_storage/models.py) | Physics of Models 1, 2, 3 (Carmona–Ludkovski), reference tables |
| [`src/gas_storage/ly_vath_pham.py`](src/gas_storage/ly_vath_pham.py) | Closed-form two-regime benchmark and its regression scheme |
| [`src/gas_storage/market.py`](src/gas_storage/market.py) | Facility on a real forward curve: exact intrinsic DP, LSMC, OU calibration |
| [`src/gas_storage/greeks.py`](src/gas_storage/greeks.py) | Forward deltas by contract month (exact intrinsic, LSMC pathwise, full-revaluation control) and delta-hedging backtest |
| [`src/gas_storage/data.py`](src/gas_storage/data.py) | Public data loaders: Henry Hub spot (EIA), Henry Hub futures strip |
| [`scripts/stylized_example.py`](scripts/stylized_example.py) | README example (value, deltas, hedging backtest) on a public stylised curve |
| [`scripts/value_hh_storage.py`](scripts/value_hh_storage.py) | Intrinsic vs extrinsic value of a storage year on today's Henry Hub curve |
| [`tests/`](tests) | Known-solution tests and bit-for-bit reproduction of the notebooks |
| [`notebooks/00_demarrage.ipynb`](notebooks/00_demarrage.ipynb) | Starter (opens in Colab): check, curve, calibration, intrinsic vs extrinsic, public desk forecasts and scores |
| [`notebooks/01_validation_ly_vath_pham.ipynb`](notebooks/01_validation_ly_vath_pham.ipynb) | Switching scheme vs closed-form solution, convergence in N, Δt, T |
| [`notebooks/02_gas_storage_blsm.ipynb`](notebooks/02_gas_storage_blsm.ipynb) | Models 1 and 2, Carmona–Ludkovski tables, figures, annex (estimator comparison, basis degree, convergence, P&L / VaR) |
| [`notebooks/03_multifactor_jumps.ipynb`](notebooks/03_multifactor_jumps.ipynb) | Model 3: two-factor price with jumps, value surface, jump-intensity sensitivity |
| [`docs/storage_research_note.pdf`](docs/storage_research_note.pdf) | Research note (English, 4 pages): storage valuation and hedging on the EIA STEO Henry Hub path; source, figures and run script in [`docs/`](docs) |
| [`report/memoire_switching_optimal_FR.pdf`](report/memoire_switching_optimal_FR.pdf) | Full thesis (French, 20 pages) |
| [`figures/`](figures) | Figures used in this README |

```bash
pip install -r requirements.txt     # pinned versions, Python 3.13
pip install -e .                    # the gas_storage package
python -m pytest -m "not slow"      # known-solution tests, about 1 minute
python -m pytest -m slow            # full-size reproductions (Tables 3-4, notebook 01), tens of minutes
python scripts/value_hh_storage.py  # storage year on today's Henry Hub curve -> output/
```

The notebooks import the engine from the package (they also work from a plain clone, without `pip install -e .`).
`tests/test_reproduce_notebooks.py` checks that the package gives **bit-for-bit** the numbers of the original
notebook code (kept frozen in `tests/legacy_notebooks.py`), so the results above are unchanged.

### Known-solution tests (desk rule: no valuation without one)

| Test | Known solution | Tolerance |
|---|---|---|
| Ly Vath & Pham, 3 prices around x\* | closed form | < 0.5% |
| Carmona–Ludkovski reference case | 9.35 (paper), 9.29 (notebook) | 1.5%, exact to 2 decimals |
| Carmona–Ludkovski Table 3 and Table 4 (slow) | paper values, monotonicities | as in the notebook |
| Intrinsic DP, two-month curve | b − a(1+fuel) − costs | 1e-9 |
| Market LSMC with σ → 0 | exact intrinsic DP | < 1% |
| Simulated spot | E[S_t] = F(0,t) | < 2% |
| OU calibration on simulated data | true κ, σ | 35%, 5% |
| Intrinsic delta, two-month curve | −(1+fuel) and +1 | 1e-12 |
| Intrinsic delta vs finite differences of the DP | exact | 1e-8 |
| LSMC pathwise delta vs full revaluation (retrained, same seeds) | envelope theorem | 0.03 |
| Hedge gains | martingale: mean 0 | 4 s.e. |

## Market valuation: intrinsic vs extrinsic

`scripts/value_hh_storage.py` values one storage year (default April to March, fill in 120 days, empty in
60 days, normalised capacity) against the current Henry Hub futures strip:

- **intrinsic**: exact dynamic programming on the forward curve (value lockable today with a static hedge);
- **total**: the same decoupled LSMC engine, under a one-factor price centred on the curve,
  S_t = F(0,t)·exp(Y_t − v(t)/2) with Y an OU calibrated on Henry Hub spot (robust estimator, so that
  the few winter spikes do not become a permanent volatility);
- **extrinsic** = total − intrinsic, with convergence in N, seeds and a κ × σ sensitivity grid.

Before the real run it re-checks the σ → 0 limit on the day's curve. The report (with raw prices)
goes to `output/`, which is git-ignored.

## Forward deltas by contract month and delta hedging

`gas_storage.greeks` turns the value into a hedgeable book: the delta of contract *k* is the change in
present value for +1 $/MMBtu on that month (MMBtu of contract per MMBtu of capacity; negative = injection
month, positive = withdrawal month).

- **Intrinsic**: exact. The intrinsic value is a max of functions linear in the curve, so its delta is the
  discounted net volume of the optimal schedule in month *k* (injections grossed up by the fuel).
- **LSMC**: pathwise. Since S_m = F_k·exp(Y_m − v_m/2) for every day of month *k*, the derivative of each
  path's cash flows is the traded volume times S_m/F_k; re-optimising after a bump has no first-order effect
  (envelope theorem), which a full revaluation checks.
- **Backtest**: contracts priced in the model (average of E_t[S_m] over the month), weekly rebalancing with
  conditional deltas regressed on independent training paths, P&L measured on fresh paths.

**Example on a stylised curve.** Exchange prices (CME/NYMEX) are licensed, so this repository publishes
neither them nor any figure computed from them. The example below uses a synthetic curve,
F(month) = 3.0 + 0.6·cos(2π(month − 1)/12) $/MMBtu (peak in January, trough in July), with κ = 13 and
σ = 0.78 calibrated on EIA Henry Hub spot (public domain). Storage year April 2027 to March 2028,
N = 1000, N_eval = 10000; reproduce with `python scripts/stylized_example.py` (about 4 minutes). For the
same analysis on today's market curve, run `scripts/value_hh_storage.py` (private output in `output/`).

Value: intrinsic 0.902, extrinsic 0.337, total 1.239 ± 0.007 $/MMBtu of capacity (σ → 0 check: −0.50%).

Deltas in MMBtu per MMBtu of capacity (LSMC 95% half-width ≤ 0.004):

| Month | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 01 | 02 | 03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Intrinsic | 0 | 0 | −0.247 | −0.255 | −0.254 | −0.228 | 0 | 0 | +0.464 | +0.494 | 0 | 0 |
| LSMC | −0.053 | −0.110 | −0.173 | −0.205 | −0.176 | −0.078 | +0.028 | +0.112 | +0.214 | +0.283 | +0.224 | +0.092 |

Full revaluation (retrained LSMC, ±2% bump, same seeds) gives −0.054 (Apr), −0.205 (Jul), +0.269 (Jan)
against −0.053, −0.205, +0.283 pathwise; the January gap (0.014) is the LSMC re-optimisation noise, within
the 0.03 tolerance of the test. With volatility the injection is spread over the year (the facility trades
the spot's mean reversion), so the intrinsic hedge is not the right hedge.

Std of the discounted P&L on 4000 fresh paths ($/MMBtu of capacity, mean ≈ 1.24 in every case; mean
hedge gain within 2 s.e. of 0):

| Hedge | Monthly futures (expire before delivery) | Hedged to the end of the delivery month |
|---|---|---|
| None | 0.365 | 0.365 |
| Static, intrinsic deltas | 0.275 | 0.271 |
| Static, LSMC deltas at t = 0 | 0.228 | 0.178 |
| Dynamic, weekly | 0.197 | 0.071 |
| Dynamic, daily | 0.197 | 0.050 |

With monthly futures only, a floor of about 0.2 remains whatever the hedge: it is the spot risk inside the
delivery month (half-life of 13 days, so a monthly contract barely sees it), which is where the extrinsic
value is earned. Hedging each month to its end (balance-of-month / daily products) removes about 85% of
the risk.

**Caveat, LSMC bias on the deltas.** At σ → 0 the LSMC value is within 0.5% of the intrinsic, but its
deltas need not be: when two months are almost equivalent once discounted, a tiny value error can move
a large volume from one to the other, because the hat basis in inventory (13 nodes by default) cannot
follow every kink of the value. More nodes (`n_nodes=31`, with `n_grid` a multiple) reduce the artefact;
read the per-month hedge to about ±0.02 and check it against a full revaluation (`greeks.fd_deltas`).

## Limitations and next steps

- **Model 2 vs Model 3 fuel convention**: in notebook 02 (Model 2) gas losses add to the injected *volume*
  (cost (rate + loss)·g·dt), in notebook 03 (Model 3) they add to the *price* (cost rate·(g + loss)·dt).
  Both are kept as in the thesis; to be harmonised.
- **Market model**: one OU factor on spot, so long-dated forward volatility is under-represented; spikes are
  excluded from σ (a jump factor as in Model 3 is the natural next step); no ratchets, bid/ask or financing cost.

- **Basis truncation** in low-rate configurations: a richer basis or a non-polynomial approximator (Deep BSDE)
  would reduce the bias.
- **Greeks**: forward deltas are in `gas_storage.greeks` (pathwise, checked by full revaluation). Gamma and
  vega, and a finer inventory basis to remove the delta artefact, are next.
- **Correlated multi-commodity dynamics** for spread trading, of which Model 3 is a first step.

## References

- R. Carmona, M. Ludkovski (2010). *Valuation of energy storage: an optimal switching approach.* Quantitative Finance, 10(4).
- B. Djehiche, S. Hamadène, A. Popier (2009). *A finite horizon optimal multiple switching problem.* SIAM J. Control Optim., 48(4).
- V. Ly Vath, H. Pham (2007). *Explicit solution to an optimal switching problem in the two-regime case.* SIAM J. Control Optim.
- F. Longstaff, E. Schwartz (2001). *Valuing American options by simulation: a simple least-squares approach.* Review of Financial Studies.
