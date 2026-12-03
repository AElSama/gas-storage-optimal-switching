"""Numbers of the storage research note, on the EIA STEO Henry Hub path (public domain).

    python docs/steo_run.py <mode> <outdir>     mode in: base conv grid1 grid2 fd

Each mode writes <outdir>/res_<mode>.json; run the five in parallel (about 25 min each on
one core). The merged results are in docs/steo_results.json. The STEO workbook is downloaded
from EIA and cached in <outdir>.
"""
import json, sys, time
from datetime import date, timedelta
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gas_storage import market as MK, greeks as G
mode, SP = sys.argv[1], Path(sys.argv[2])
STEO = "https://www.eia.gov/outlooks/steo/xls/STEO_m.xlsx"   # November 2026 edition used
SP.mkdir(parents=True, exist_ok=True)
x = SP / "STEO_m.xlsx"
if not x.exists():
    import requests
    x.write_bytes(requests.get(STEO, timeout=60).content)
import pandas as pd
df = pd.read_excel(x, "2tab", header=None)
r = df[df[0] == "NGHHUUS"].index[0]
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
c = {}
for y, m, v in zip(df.iloc[2, 2:].ffill(), df.iloc[3, 2:], df.iloc[r, 2:]):
    d0 = date(int(y), MON.index(m) + 1, 1)
    if date(2027, 1, 1) <= d0 <= date(2027, 12, 1):
        c[str(d0)] = float(v)
months = [date.fromisoformat(k) for k in c]
val = date(2026, 12, 3)
curve = MK.ForwardCurve(val, months, np.array(list(c.values())), source="EIA STEO Nov 2026")
fac = MK.Facility(); start, end = date(2027, 4, 1), date(2028, 1, 1)
# robust OU calibration on 3 years of EIA daily spot (MK.calibrate_ou), see steo_results.json
K, SIG = 13.012478195047025, 0.7840935458468307
NN = 61; KW = dict(n_nodes=NN)
out = {}
def log(k, v):
    out[k] = v; print(k, v, flush=True)
    (SP / f"res_{mode}.json").write_text(json.dumps(out, indent=1, default=float))
def split(k, s, N, N_eval, seeds=(83, 84)):
    t = time.time()
    o = MK.value_split(curve, fac, val, start, end, k, s, N=N, N_eval=N_eval, n_grid=2*NN-1,
                       seed_backward=seeds[0], seed_forward=seeds[1], **KW)
    o["secs"] = time.time() - t; return o
if mode == "base":
    o = split(K, SIG, 1000, 10000)
    log("base", {k: o[k] for k in ("intrinsic", "extrinsic", "total", "ci95", "secs")})
    cc = o["schedule"]["c"]; days = [val + timedelta(days=i) for i in range(len(o["schedule"]["action"]))]
    plan = {}
    for m in sorted({date(x.year, x.month, 1) for x in days if x >= start}):
        idx = [i for i, x in enumerate(days) if date(x.year, x.month, 1) == m]
        dc = np.diff(cc[idx[0]: idx[-1] + 2]); plan[str(m)] = [float(dc[dc > 0].sum()), float(-dc[dc < 0].sum()), float(cc[idx[-1] + 1])]
    log("plan", plan)
    phys = MK.make_market_storage(curve, fac, val, start, end, K, SIG, **KW)
    res = MK.lsmc_value(phys, N=1000, N_eval=10000, n_grid=2*NN-1)
    di = G.intrinsic_deltas(phys, fac, curve)
    pw = G.pathwise_deltas(phys, res["cont_coefs"], curve, fac.fuel_in, N_eval=10000)
    log("deltas", {"months": [str(m) for m in months], "intrinsic": list(map(float, di)),
                   "lsmc": list(map(float, pw["delta"])), "ci": list(map(float, pw["ci95"]))})
    bt = {}
    for thr in (False, True):
        for reb in (7, 1):
            r = G.hedge_backtest(phys, res["cont_coefs"], curve, fac.fuel_in, intrinsic_delta=di,
                                 rebalance_days=reb, through_delivery=thr, N_train=2000, N_test=4000)
            bt[f"thr={thr},reb={reb}"] = {k: [float(np.mean(r[k])), float(np.std(r[k], ddof=1))]
                                          for k in ("unhedged", "static", "intrinsic", "dynamic")}
            bt[f"thr={thr},reb={reb}"]["gain"] = [r["hedge_gain_mean"], r["hedge_gain_se"]]
            log("bt", bt)
elif mode == "conv":
    for N, sd in [(500, (83, 84)), (1000, (183, 184)), (1000, (283, 284)), (2000, (83, 84))]:
        o = split(K, SIG, N, 10000, sd); log(f"{N}_{sd}", [o["total"], o["ci95"], o["extrinsic"], o["secs"]])
elif mode.startswith("grid"):
    ks = {"grid1": [5.0, 13.0], "grid2": [30.0]}[mode]
    for k in ks:
        for s in (0.5, 0.78, 1.0, 2.06):
            o = split(k, s, 500, 5000); log(f"{k}_{s}", o["extrinsic"])
elif mode == "fd":
    ks = [months.index(date(2027, 4, 1)), months.index(date(2027, 11, 1))]
    fd = {}
    for k in ks:
        h = 0.02 * curve.prices[k]; v = []
        for sg in (1, -1):
            ph = MK.make_market_storage(G.bumped_curve(curve, k, sg * h), fac, val, start, end, K, SIG, **KW)
            v.append(MK.lsmc_value(ph, N=1000, N_eval=10000, n_grid=2*NN-1)["value"])
        fd[k] = (v[0] - v[1]) / (2 * h)
    log("fd", {str(months[k]): v for k, v in fd.items()})
log("done", True)
