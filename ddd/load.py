"""Electric load (GW) from degree-days. No Streamlit, no downloads: the coefficients are fitted once by tools/fit_load.py and stored in data/load_fit.json."""
from __future__ import annotations
import functools, json
import numpy as np, pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday, USLaborDay, USMemorialDay, USThanksgivingDay
from . import core as C

FIT = C.DATA / "load_fit.json"
REGS = ("PJM RTO", "PJM East", "PJM West", "PJM DOM", "NYISO", "ERCOT")  # ConUS Gas is a gas region: no electric load
BASE = pd.Timestamp("2026-01-01")  # zero of the growth term
TERMS = ["const", "growth", "hdd", "cdd", "sat", "sun_hol", "hdd_prev", "cdd_prev", "hdd>15", "hdd>30", "cdd>8", "sin1", "cos1", "sin2", "cos2"]


class _Cal(AbstractHolidayCalendar):  # the days that run like a Sunday
    rules = [Holiday("New Year", month=1, day=1), USMemorialDay, Holiday("July 4", month=7, day=4), USLaborDay, USThanksgivingDay, Holiday("Christmas", month=12, day=25)]


@functools.lru_cache(maxsize=4)
def _holidays(y0, y1):
    return frozenset(_Cal().holidays(f"{y0}-01-01", f"{y1}-12-31").strftime("%Y-%m-%d"))


def features(dd, before=None):
    """One row per day of `dd` (index YYYY-MM-DD, consecutive; columns hdd, cdd). `before` = (hdd, cdd) of the day before the first row;
    without it the first day is taken to follow a day like itself."""
    i = pd.to_datetime(dd.index)
    h, k = dd["hdd"].to_numpy(float), dd["cdd"].to_numpy(float)
    h0, k0 = before if before is not None else (h[0], k[0])
    wd = np.array([x.weekday() for x in i])
    hol = np.isin(np.asarray(dd.index, dtype=str), list(_holidays(i[0].year, i[-1].year)))
    a = 2 * np.pi * np.array([x.timetuple().tm_yday for x in i]) / 365.25
    return np.column_stack([np.ones(len(i)), (i - BASE).days.to_numpy() / 365.25, h, k, (wd == 5) & ~hol, (wd == 6) | hol, np.r_[h0, h[:-1]], np.r_[k0, k[:-1]],
                            np.maximum(h - 15, 0), np.maximum(h - 30, 0), np.maximum(k - 8, 0), np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)]).astype(float)


def load_fit():
    return json.loads(FIT.read_text()) if FIT.exists() else None


def has(fit, reg, mode):
    return bool(fit) and reg in fit["modes"].get(mode, {})


def predict(fit, reg, mode, dd, before=None):
    """Daily average and peak-hour load in GW for these degree-days."""
    f, x = fit["modes"][mode][reg], features(dd, before)
    return pd.DataFrame({s: x @ np.array(f[s]["coef"]) for s in ("avg", "peak")}, index=dd.index)


def normal_dd(nm, dates):
    """30Y normal degree-days for these dates plus the day before, or (None, None) if any is missing."""
    prev = (pd.Timestamp(dates[0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if not nm or any(d[5:] not in nm for d in (prev, *dates)):
        return None, None
    return pd.DataFrame([nm[d[5:]][:2] for d in dates], index=list(dates), columns=["hdd", "cdd"]), tuple(nm[prev[5:]][:2])


def per_degree(fit, reg, mode, dd, col):
    """Average GW added by one more HDD (or CDD) on every one of these days, at these conditions."""
    if not has(fit, reg, mode) or not len(dd):
        return None
    up = dd.copy()
    up[col] += 1
    return float((predict(fit, reg, mode, up) - predict(fit, reg, mode, dd))["avg"].mean())


def outlook(fit, reg, mode, bl, nm=None, before=None, cur=None, prev=None):
    """Load for the blend `bl` (daily hdd / cdd from today), or None where there is no fit.
    days: per day, load in GW (avg, peak) and the same with 30Y normal weather (avg_n, peak_n; NaN without normals).
    rev: average GW change vs the earlier run over days 1-7 and 1-14, from like-for-like blends `cur` and `prev` (None where a day is missing)."""
    if not has(fit, reg, mode) or len(bl) < 7:
        return None
    dd = bl[["hdd", "cdd"]].iloc[:28]
    out = predict(fit, reg, mode, dd, before)
    nd, nb = normal_dd(nm, dd.index)
    out[["avg_n", "peak_n"]] = np.nan if nd is None else predict(fit, reg, mode, nd, nb).to_numpy()
    rev = {}
    for n in (7, 14):
        ds = list(dd.index[:n])
        ok = cur is not None and prev is not None and len(ds) == n and all(d in cur.index and d in prev.index for d in ds)
        rev[n] = float((predict(fit, reg, mode, cur.loc[ds], before) - predict(fit, reg, mode, prev.loc[ds], before))["avg"].mean()) if ok else None
    return {"days": out, "rev": rev, "mape": {s: fit["modes"][mode][reg][s]["mape"] for s in ("avg", "peak")}, "through": fit["through"]}
