"""Reproduce the README's market-model numbers on a STYLISED forward curve.

    python scripts/stylized_example.py

Exchange prices (CME/NYMEX) are licensed: they are not republished here, nor
any figure computed from them. The README's examples therefore use a public,
synthetic curve F(month) = 3.0 + 0.6 cos(2 pi (month - 1) / 12) $/MMBtu
(winter peak in January, summer trough in July) and the OU parameters
calibrated on EIA Henry Hub spot (public domain): kappa = 13, sigma = 0.78.
Run scripts/value_hh_storage.py for the same analysis on today's market curve
(private output, git-ignored).
"""
from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gas_storage import greeks as G, market as MK  # noqa: E402

VAL, START, END = date(2026, 12, 3), date(2027, 4, 1), date(2028, 4, 1)
KAPPA, SIGMA = 13.0, 0.78


def stylized_curve():
    months = [date(2027, m, 1) for m in range(1, 13)] + [date(2028, m, 1) for m in range(1, 4)]
    return MK.ForwardCurve(VAL, months, [3.0 + 0.6 * np.cos(2 * np.pi * (m.month - 1) / 12)
                                         for m in months], source="stylised")


def main():
    t0 = time.time()
    curve, fac = stylized_curve(), MK.Facility()
    det = MK.value_split(curve, fac, VAL, START, END, KAPPA, 1e-3, N=500, N_eval=2000)
    print(f"sigma -> 0: intrinsic {det['intrinsic']:.4f}, LSMC {det['total']:.4f}, "
          f"gap {det['extrinsic'] / det['intrinsic']:+.2%}")
    out = MK.value_split(curve, fac, VAL, START, END, KAPPA, SIGMA, N=1000, N_eval=10000)
    print(f"intrinsic {out['intrinsic']:.3f} | extrinsic {out['extrinsic']:.3f} | "
          f"total {out['total']:.3f} ± {out['ci95']:.3f}")

    ph, cc = out["phys"], out["lsmc"]["cont_coefs"]
    di = G.intrinsic_deltas(ph, fac, curve, out["schedule"])
    pw = G.pathwise_deltas(ph, cc, curve, fac.fuel_in, N_eval=10000)
    sel = [k for k, m in enumerate(curve.months) if m >= START]
    print("| Month | " + " | ".join(f"{curve.months[k]:%m}" for k in sel) + " |")
    print("|---" * (len(sel) + 1) + "|")
    print("| Intrinsic | " + " | ".join(f"{di[k]:+.3f}" for k in sel) + " |")
    print("| LSMC | " + " | ".join(f"{pw['delta'][k]:+.3f}" for k in sel) + " |")
    print(f"max LSMC delta 95% half-width: {pw['ci95'][sel].max():.3f}")

    ks = [sel[0], sel[3], sel[9]]
    fd = G.fd_deltas(curve, fac, VAL, START, END, KAPPA, SIGMA, contracts=ks, N=1000, N_eval=10000)
    print("full revaluation vs pathwise: " + ", ".join(
        f"{curve.months[k]:%b} {fd[k]:+.3f} / {pw['delta'][k]:+.3f}" for k in ks))

    rows = {}
    for bom in (False, True):
        for reb in (7, 1):
            bt = G.hedge_backtest(ph, cc, curve, fac.fuel_in, intrinsic_delta=di,
                                  through_delivery=bom, rebalance_days=reb, N_train=4000, N_test=4000)
            rows[(bom, reb)] = bt
            print(f"through_delivery={bom} rebalance={reb}: mean {bt['unhedged'].mean():.3f}, "
                  f"hedge gain {bt['hedge_gain_mean']:+.4f} ± {2 * bt['hedge_gain_se']:.4f}")
    print("| Hedge | Monthly futures (expire before delivery) | Hedged to the end of the delivery month |")
    print("|---|---|---|")
    for lab, key, reb in [("None", "unhedged", 7), ("Static, intrinsic deltas", "intrinsic", 7),
                          ("Static, LSMC deltas at t = 0", "static", 7),
                          ("Dynamic, weekly", "dynamic", 7), ("Dynamic, daily", "dynamic", 1)]:
        print(f"| {lab} | {rows[(False, reb)][key].std():.3f} | {rows[(True, reb)][key].std():.3f} |")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
