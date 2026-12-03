"""Public market data loaders (no API key).

- Henry Hub daily spot, EIA: ``https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls``
- Henry Hub NYMEX futures by contract, Yahoo Finance chart endpoint
  (tickers ``NG<month code><yy>.NYM``, e.g. ``NGJ27.NYM`` = April 2027).

Raw prices are cached under ``./data/raw/`` (git-ignored): the desk keeps
raw prices private and only publishes derived numbers.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from .market import ForwardCurve

MONTH_CODES = "FGHJKMNQUVXZ"
EIA_HH_SPOT = "https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls"
YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1mo&interval=1d"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}

def _raw_dir(cache_dir):
    """Default cache: ./data/raw relative to where you run (git-ignored)."""
    return Path(cache_dir) if cache_dir else Path.cwd() / "data" / "raw"


def hh_ticker(year, month):
    return f"NG{MONTH_CODES[month - 1]}{year % 100:02d}.NYM"


def _get(url, timeout=30):
    import requests
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r


def fetch_hh_spot(cache_dir=None, refresh=False):
    """Henry Hub daily spot ($/MMBtu) as a pandas Series indexed by date."""
    import pandas as pd
    cache_dir = _raw_dir(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "eia_hh_spot_daily.xls"
    if refresh or not path.exists():
        path.write_bytes(_get(EIA_HH_SPOT).content)
    df = pd.read_excel(path, sheet_name="Data 1", skiprows=2)
    df.columns = ["date", "price"]
    s = df.dropna().set_index("date")["price"].astype(float)
    s = s[s > 0]
    return s.sort_index()


def _last_close(ticker):
    js = _get(YAHOO_CHART.format(ticker=ticker)).json()
    res = js["chart"]["result"][0]
    ts = res.get("timestamp") or []
    closes = res["indicators"]["quote"][0].get("close") or []
    pts = [(t, c) for t, c in zip(ts, closes) if c is not None]
    if not pts:
        return None
    t, c = pts[-1]
    return float(c), datetime.fromtimestamp(t, tz=timezone.utc).date()


def fetch_hh_curve(first_month, n_months, cache_dir=None, refresh=False):
    """Henry Hub monthly forward curve from ``first_month`` (a date, day 1)
    over ``n_months`` contracts, last available daily close of each."""
    cache_dir = _raw_dir(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"hh_curve_{first_month:%Y%m}_{n_months}.json"
    if refresh or not path.exists():
        rows = []
        y, m = first_month.year, first_month.month
        for _ in range(n_months):
            tk = hh_ticker(y, m)
            got = _last_close(tk)
            if got is None:
                raise RuntimeError(f"no price for {tk}")
            rows.append({"month": f"{y:04d}-{m:02d}-01", "ticker": tk,
                         "price": got[0], "as_of": got[1].isoformat()})
            m += 1
            if m == 13:
                y, m = y + 1, 1
        path.write_text(json.dumps(rows, indent=1))
    rows = json.loads(path.read_text())
    as_of = max(date.fromisoformat(r["as_of"]) for r in rows)
    stale = [r["ticker"] for r in rows if date.fromisoformat(r["as_of"]) != as_of]
    if stale:
        print(f"warning: older settlement for {stale} (curve as of {as_of})")
    return ForwardCurve(as_of=as_of, months=[date.fromisoformat(r["month"]) for r in rows],
                        prices=np.array([r["price"] for r in rows]),
                        source="NYMEX Henry Hub futures via Yahoo Finance",
                        tickers=[r["ticker"] for r in rows])
