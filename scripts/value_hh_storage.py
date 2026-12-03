"""Value a seasonal gas storage facility against today's Henry Hub forward curve.

    python scripts/value_hh_storage.py                # defaults below
    python scripts/value_hh_storage.py --quick        # small run to check the pipeline

Steps (each printed and written to the report):
 1. public data: Henry Hub spot (EIA) and futures strip (Yahoo); cached in data/raw/
 2. calibration of the OU factor on 3 years of spot (robust estimator)
 3. known-solution check on today's curve: sigma -> 0 must give the intrinsic value
 4. intrinsic value (exact DP) vs total LSMC value -> extrinsic value
 5. convergence in N and seeds, sensitivity to kappa and sigma

Outputs go to output/ (git-ignored: the report contains raw prices).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gas_storage import data, market as MK  # noqa: E402


def month_add(d, k):
    y, m = divmod(d.month - 1 + k, 12)
    return date(d.year + y, m + 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2027-04-01", help="storage year start")
    ap.add_argument("--months", type=int, default=12, help="storage year length")
    ap.add_argument("--inj-days", type=int, default=120)
    ap.add_argument("--wd-days", type=int, default=60)
    ap.add_argument("--cost-in", type=float, default=0.02)
    ap.add_argument("--cost-out", type=float, default=0.02)
    ap.add_argument("--fuel-in", type=float, default=0.01)
    ap.add_argument("--r", type=float, default=0.04)
    ap.add_argument("--calib-years", type=int, default=3)
    ap.add_argument("--N", type=int, default=2000)
    ap.add_argument("--N-eval", type=int, default=20000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--out", default=str(ROOT / "output"))
    a = ap.parse_args()
    if a.quick:
        a.N, a.N_eval = 300, 3000

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    start = date.fromisoformat(a.start)
    end = month_add(start, a.months)
    fac = MK.Facility(inj_days=a.inj_days, wd_days=a.wd_days, cost_in=a.cost_in,
                      cost_out=a.cost_out, fuel_in=a.fuel_in)
    log = []

    def say(s=""):
        print(s, flush=True); log.append(s)

    # 1. data -------------------------------------------------------------
    import pandas as pd
    spot = data.fetch_hh_spot(cache_dir=ROOT / "data" / "raw", refresh=a.refresh)
    today = date.today()
    first = month_add(date(today.year, today.month, 1), 1)
    n_months = (end.year - first.year) * 12 + end.month - first.month
    curve = data.fetch_hh_curve(first, n_months, cache_dir=ROOT / "data" / "raw", refresh=a.refresh)
    val = curve.as_of
    say(f"# Stockage Henry Hub : intrinsèque vs extrinsèque ({val})")
    say()
    say(f"Courbe : {curve.source}, {len(curve.months)} contrats {curve.tickers[0]} → "
        f"{curve.tickers[-1]}, derniers prix au {val}. Spot : EIA, dernier point "
        f"{spot.index[-1].date()}.")
    say()
    say("| Mois | Contrat | $/MMBtu |")
    say("|---|---|---|")
    for m, t, p in zip(curve.months, curve.tickers, curve.prices):
        say(f"| {m:%Y-%m} | {t} | {p:.3f} |")
    say()

    # 2. calibration -------------------------------------------------------
    w = spot[spot.index >= spot.index[-1] - pd.DateOffset(years=a.calib_years)]
    kappa, sigma, info = MK.calibrate_ou(w.values)
    say(f"## Calibration (spot HH, {a.calib_years} ans, {info['n']} jours)")
    say()
    say(f"- Robuste (retenu) : kappa = {kappa:.2f}/an (demi-vie {info['half_life_days']:.1f} j ouvrés), "
        f"sigma = {sigma:.2f}")
    say(f"- Brut (non retenu) : kappa = {info['kappa_raw']:.2f}, sigma = {info['sigma_raw']:.2f} ; "
        f"vol naïve des rendements journaliers = {info['naive_vol']:.2f}")
    d = np.diff(np.log(w.values))
    top = np.sort(d ** 2)[-max(1, len(d) // 100):].sum() / (d ** 2).sum()
    say(f"- 1 % des jours porte {top:.0%} de la variance des rendements : ce sont les pics "
        f"d'hiver. Un OU gaussien calé brut en ferait une vol permanente et gonflerait l'extrinsèque.")
    say()

    say(f"## Installation (unités normalisées : capacité = 1)")
    say()
    say(f"- Année de stockage {start} → {end}, valorisée au {val}, part vide, finit vide (gaz restant = 0)")
    say(f"- Remplissage {fac.inj_days} j, vidange {fac.wd_days} j, coûts {fac.cost_in}/{fac.cost_out} $/MMBtu, "
        f"fuel {fac.fuel_in:.0%}, taux {a.r:.0%}")
    say()

    def split(k, s, N=a.N, N_eval=a.N_eval, seeds=(83, 84)):
        t0 = time.time()
        o = MK.value_split(curve, fac, val, start, end, k, s, r=a.r, N=N, N_eval=N_eval,
                           n_grid=25, seed_backward=seeds[0], seed_forward=seeds[1])
        o["secs"] = time.time() - t0
        return o

    # 3. known-solution check on today's curve ----------------------------
    det = split(kappa, 1e-3, N=min(a.N, 500), N_eval=2000)
    err = det["extrinsic"] / det["intrinsic"]
    say("## Contrôle à solution connue (sigma → 0)")
    say()
    say(f"Intrinsèque exacte (DP) = {det['intrinsic']:.4f} ; LSMC avec sigma = 0.001 = "
        f"{det['total']:.4f} ; écart {err:+.2%}. " +
        ("OK (< 1 %)." if abs(err) < 0.01 else "**ÉCHEC : ne pas publier.**"))
    say()

    # 4. base case ----------------------------------------------------------
    base = split(kappa, sigma)
    cap = fac.capacity_mmbtu
    say("## Résultat (cas de base)")
    say()
    say("| | $/MMBtu de capacité | $ pour 1 000 000 MMBtu |")
    say("|---|---|---|")
    say(f"| Intrinsèque | {base['intrinsic']:.3f} | {base['intrinsic']*cap:,.0f} |")
    say(f"| Extrinsèque | {base['extrinsic']:.3f} | {base['extrinsic']*cap:,.0f} |")
    say(f"| **Total (LSMC forward ± IC95)** | **{base['total']:.3f} ± {base['ci95']:.3f}** | "
        f"{base['total']*cap:,.0f} |")
    say()
    say(f"Part extrinsèque : {base['extrinsic']/base['total']:.0%} du total. "
        f"Le LSMC forward est une borne basse : l'extrinsèque est donc plutôt sous-estimé "
        f"(le contrôle sigma → 0 donne l'ordre de grandeur du biais : {err:+.2%} de l'intrinsèque).")
    say()
    sched = base["schedule"]
    days = [val + timedelta(days=k) for k in range(len(sched["action"]))]
    say("Plan intrinsèque par mois (volume en % de capacité) :")
    say()
    say("| Mois | Injecté | Soutiré | Stock fin de mois |")
    say("|---|---|---|---|")
    c = sched["c"]
    months = sorted({date(dd.year, dd.month, 1) for dd in days if dd >= start})
    for m in months:
        idx = [k for k, dd in enumerate(days) if date(dd.year, dd.month, 1) == m]
        dc = np.diff(c[idx[0]: idx[-1] + 2])
        say(f"| {m:%Y-%m} | {abs(dc[dc > 0].sum()):.0%} | {abs(dc[dc < 0].sum()):.0%} | {c[idx[-1] + 1]:.0%} |")
    say()

    results = {"as_of": str(val), "start": str(start), "end": str(end),
               "facility": fac.__dict__, "r": a.r, "kappa": kappa, "sigma": sigma,
               "deterministic_check": {"intrinsic": det["intrinsic"], "lsmc": det["total"], "rel_err": err},
               "base": {k: base[k] for k in ("intrinsic", "extrinsic", "total", "ci95")},
               "N": a.N, "N_eval": a.N_eval}

    # 5. robustness -----------------------------------------------------------
    say("## Robustesse")
    say()
    say("Convergence (graines backward/forward, N trajectoires backward) :")
    say()
    say("| N | graines | Total | IC95 | Extrinsèque |")
    say("|---|---|---|---|---|")
    conv = []
    for N, seeds in [(a.N // 2, (83, 84)), (a.N, (83, 84)), (a.N, (183, 184)), (a.N, (283, 284)),
                     (a.N * 2, (83, 84))]:
        o = base if (N, seeds) == (a.N, (83, 84)) else split(kappa, sigma, N=N, seeds=seeds)
        conv.append((N, seeds, o["total"], o["ci95"], o["extrinsic"]))
        say(f"| {N} | {seeds} | {o['total']:.3f} | {o['ci95']:.3f} | {o['extrinsic']:.3f} |")
    say()
    results["convergence"] = conv

    say("Sensibilité de l'extrinsèque ($/MMBtu) à kappa et sigma "
        "(N = {}, N_eval = {}) :".format(a.N // 2, a.N_eval // 2))
    say()
    ks = sorted({5.0, round(kappa, 1), 30.0})
    ss = sorted({0.5, round(sigma, 2), 1.0, round(info["sigma_raw"], 2)})
    say("| kappa \\ sigma | " + " | ".join(f"{s:.2f}" for s in ss) + " |")
    say("|---" * (len(ss) + 1) + "|")
    grid = {}
    for k in ks:
        row = []
        for s in ss:
            o = split(k, s, N=a.N // 2, N_eval=a.N_eval // 2)
            grid[f"{k}_{s}"] = o["extrinsic"]
            row.append(f"{o['extrinsic']:.3f}")
        say(f"| {k:.1f} | " + " | ".join(row) + " |")
    say()
    results["sensitivity_extrinsic"] = grid

    say("## Limites")
    say()
    say("- Un facteur OU sur le spot : la vol des contrats lointains est sous-représentée "
        "(sigma·e^(-kappa·T)), l'extrinsèque vient surtout des variations court terme. "
        "Un second facteur de niveau (ou les sauts du Modèle 3) est l'étape suivante.")
    say("- Pics d'hiver exclus de sigma par construction : ils ajouteraient de la valeur "
        "(chaque pic est une occasion de vendre), donc le total est plutôt conservateur.")
    say("- Pas de contrainte de stock à date (ratchets), pas de marge bid/ask ni de coût de financement du stock.")
    say("- kappa est mal identifié sur le spot (5 à 30/an selon la fenêtre) : lire la table de sensibilité.")

    (out / f"hh_storage_{val}.md").write_text("\n".join(log) + "\n")
    (out / f"hh_storage_{val}.json").write_text(json.dumps(results, indent=1, default=str))
    try:
        plot(curve, base, val, start, end, out / f"hh_storage_{val}.png")
    except ImportError:
        pass
    print(f"\nwritten to {out}")


def plot(curve, base, val, start, end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phys = base["phys"]; sched = base["schedule"]
    days = np.array([val + timedelta(days=k) for k in range(phys["M"] + 1)])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.step(days, phys["F"], where="post", color="#2c3e50", lw=1.8, label="Forward HH ($/MMBtu)")
    ax.set_ylabel("$/MMBtu"); ax.grid(alpha=.25)
    ax2 = ax.twinx()
    ax2.fill_between(days, sched["c"] * 100, color="#d95f0e", alpha=0.25, step="post",
                     label="Stock, plan intrinsèque (%)")
    ax2.set_ylabel("Stock (% capacité)"); ax2.set_ylim(0, 105)
    ax.axvline(start, color="grey", ls=":", lw=1)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    ax.set_title(f"Intrinsèque {base['intrinsic']:.3f}, extrinsèque {base['extrinsic']:.3f}, "
                 f"total {base['total']:.3f} ± {base['ci95']:.3f} $/MMBtu (au {val})", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
