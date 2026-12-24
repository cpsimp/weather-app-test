"""Trader helpers (no Streamlit): storage-week and monthly totals, exceedance odds, peak-load extremes, gas-basin freeze watch, desk strip."""
from __future__ import annotations
import calendar, datetime as dt
import numpy as np, pandas as pd
from . import core as C, runs as R


# ---------------------------------------------------------------- periods: EIA storage weeks (Sat-Fri) and calendar months
def periods(T, n_weeks=5, n_months=2):
    out = []
    sat = T - dt.timedelta(days=(T.weekday() - 5) % 7)  # most recent Saturday
    for i in range(n_weeks):
        s = sat + dt.timedelta(days=7 * i)
        e = s + dt.timedelta(days=6)
        out.append((f"Storage wk {s:%b %d}-{e:%b %d}", s, e, f"{e + dt.timedelta(days=6):%a %b %d}"))
    y, m = T.year, T.month
    for _ in range(n_months):
        s, e = dt.date(y, m, 1), dt.date(y, m, calendar.monthrange(y, m)[1])
        out.append((f"{s:%B %Y}", s, e, ""))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def earliest_start(per):
    return min(p[1] for p in per)


def period_frame(per, bd, act, nm, T, col):
    """Totals per period: observed days (before today) + blended forecast days. Normals are summed over the SAME covered days."""
    Ti = T.isoformat()
    rows = []
    for lab, s, e, rep in per:
        ds = [(s + dt.timedelta(k)).isoformat() for k in range((e - s).days + 1)]
        a_sum = f_sum = 0.0
        a_n = f_n = 0
        used = []
        for d in ds:
            if d < Ti and act is not None and d in act.index:
                a_sum += act.at[d, col]; a_n += 1; used.append(d)
            elif d >= Ti and d in bd.index:
                f_sum += bd.at[d, col]; f_n += 1; used.append(d)
        if not used:
            continue
        r = {"Period": lab, "EIA report": rep, "Days": f"{a_n + f_n}/{len(ds)}", "Observed": a_sum if a_n else None, "Forecast": f_sum if f_n else None, "Total": a_sum + f_sum}
        for nme, wi in (("30Y", 0), ("10Y", 1)):
            if nm:
                i = (0 if col == "hdd" else 1) + 2 * wi
                nv = [nm[d[5:]][i] for d in used if d[5:] in nm]
                r[f"Normal {nme}"] = sum(nv) if nv else None
                r[f"vs {nme}"] = (a_sum + f_sum - sum(nv)) if nv else None
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ensemble members: exceedance odds
def ens_members(reg, mks, mode, start):
    """{model: (times, (Tw, H, Cd))} for this weighting. Models that fail are skipped."""
    out = {}
    for mk in mks:
        try:
            t, Tc = C.fetch_raw_members(reg, mk, start)
            out[mk] = (list(t), C.weigh(Tc, C.wvec(reg, mode)))
        except Exception:
            pass
    return out


def wpct(v, w, q):
    o = np.argsort(v)
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    cw = (np.cumsum(w) - w / 2) / w.sum()
    return float(np.interp(q / 100, cw, v))


def pooled(E, a, b, col):
    """Weekly/period totals per member for days a..b, pooled over models that cover the whole span (each model equal weight)."""
    vals, wts, used = [], [], []
    for mk, (t, (Tw, H, Cd)) in E.items():
        if Tw.shape[1] < b:
            continue
        keep = ~np.isnan(Tw[:, a:b]).any(1)
        if keep.sum() < 5:
            continue
        X = (H if col == "hdd" else Cd)[keep, a:b].sum(1)
        vals.append(X); wts.append(np.full(len(X), 1 / len(X))); used.append(mk)
    if not vals:
        return None, None, []
    return np.concatenate(vals), np.concatenate(wts), used


def exceed(vals, wts, thr):
    return float(wts[vals > thr].sum() / wts.sum() * 100)


# ---------------------------------------------------------------- peak-load temperatures (daily lows / highs)
def fetch_extremes_modes(reg, mk, start):
    """One download -> (times, {mode: (mins[member, day], maxs[member, day])}) for both weightings."""
    _, days, kind, mid = C.MODELS[mk]
    end = (start + dt.timedelta(days=days - 1)).isoformat()
    raw = C.get_multi(C.ENS, dict(temperature_unit="fahrenheit", timezone=C.TZ, daily="temperature_2m_min,temperature_2m_max",
                                  start_date=start.isoformat(), end_date=end, models=mid), C.pts(reg))
    d0 = raw[0]["daily"]
    kmin = sorted(k for k in d0 if k.startswith("temperature_2m_min"))
    kmax = sorted(k for k in d0 if k.startswith("temperature_2m_max"))
    arr = lambda ks: np.array([[[np.nan if v is None else v for v in it["daily"][k]] for k in ks] for it in raw], float)  # city, member, day
    mn, mx = arr(kmin), arr(kmax)

    def avg(X, w):
        w = w[:, None, None]
        ok = ~np.isnan(X)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.where(ok, X, 0) * w).sum(0) / np.where(ok, w, 0).sum(0)
    return list(d0["time"]), {m: (avg(mn, C.wvec(reg, m)), avg(mx, C.wvec(reg, m))) for m in C.MODES}


def fetch_extremes(reg, mk, start, mode):
    """Weighted daily min and max temperature per ensemble member: (times, mins[member, day], maxs[member, day])."""
    t, m = fetch_extremes_modes(reg, mk, start)
    return (t, *m[mode])


def extremes_frame(parts, hot):
    """Per day P10 / mean / P90 and the most extreme member, pooling models equally. hot=False -> daily LOWS, True -> daily HIGHS."""
    n = min(len(t) for t, _, _ in parts.values())
    times = next(iter(parts.values()))[0][:n]
    rows = []
    for j in range(n):
        v, w = [], []
        for t, mn, mx in parts.values():
            x = (mx if hot else mn)[:, j]
            x = x[~np.isnan(x)]
            if len(x):
                v.append(x); w.append(np.full(len(x), 1 / len(x)))
        if not v:
            continue
        v, w = np.concatenate(v), np.concatenate(w)
        rows.append({"date": times[j], "p10": wpct(v, w, 10), "mean": float(np.average(v, weights=w)), "p90": wpct(v, w, 90), "extreme": float(v.max() if hot else v.min())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- gas production basins: freeze-off watch
# name: (lat, lon, approx dry gas Bcf/d, onset low F, severe low F, confidence). The Bcf/d figures are rough 2025 estimates; the thresholds are judgement calls:
# onset = lows where freeze-offs typically START (some curtailments), severe = lows where losses typically become large.
# Only the Permian onset range (Midland lows of 20-35F, accelerating below 20F) comes straight from published analysis (SynMax); the rest are calibrated to
# what was reported in Uri (Feb 2021), Elliott (Dec 2022) and Heather (Jan 2024). Duration, wind, snow/ice and power outages all matter beyond the number.
BASINS = {
    "Appalachia":   (39.63, -79.96, 36.0, 10, 0, "medium: better winterized; Elliott (Pittsburgh about -4F) cut roughly 10 Bcf/d"),
    "Permian":      (31.99, -102.08, 27.0, 25, 15, "medium-high: lows of 20-35F start freeze-offs, accelerating below 20F; least weatherized"),
    "Haynesville":  (32.52, -93.75, 15.0, 20, 10, "medium: about 10F at Shreveport cut ~1.2 Bcf/d; Uri took 4+ Bcf/d"),
    "Eagle Ford":   (29.10, -97.30, 7.0, 22, 12, "low: little basin-specific data, set close to the Gulf Coast pattern"),
    "Anadarko":     (35.47, -97.52, 7.0, 15, 5, "low-medium: large declines in Jan 2024 (Heather)"),
    "Bakken":       (48.15, -103.62, 3.5, 0, -15, "low: built for deep cold; losses in Elliott came at far lower lows"),
    "DJ / Rockies": (40.42, -104.71, 4.5, 5, -5, "low: winterized, but Rockies losses started early in Uri and Elliott"),
}


def basin_defaults():
    return pd.DataFrame([{"Basin": k, "Bcf/d (approx)": v[2], "Onset low °F": v[3], "Severe low °F": v[4], "Confidence": v[5]} for k, v in BASINS.items()])


def fetch_basins():
    P = [(v[0], v[1], k) for k, v in BASINS.items()]
    raw = C.get_multi(C.FCST, dict(daily="temperature_2m_min,temperature_2m_max,snowfall_sum,wind_gusts_10m_max", temperature_unit="fahrenheit", wind_speed_unit="mph",
                                   precipitation_unit="inch", timezone=C.TZ, forecast_days=16), P)
    col = lambda k: np.array([[np.nan if v is None else v for v in it["daily"][k]] for it in raw], float)
    return list(raw[0]["daily"]["time"]), col("temperature_2m_min"), col("snowfall_sum"), col("wind_gusts_10m_max")


def exposed(lows, thr, bcfd):
    """Bcf/d of production in basins whose forecast low is at or below that basin's threshold, per day. thr, bcfd: arrays per basin."""
    thr, bcfd = np.asarray(thr, float)[:, None], np.asarray(bcfd, float)[:, None]
    return ((lows <= thr) * bcfd).sum(0)


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def basin_summary(dates, lows, on, sev, bcfd, names):
    rows = []
    for i, n in enumerate(names):
        j = int(np.nanargmin(lows[i]))
        rows.append({"Basin": n, "Bcf/d": bcfd[i], "Onset °F": on[i], "Severe °F": sev[i], "Coldest low": lows[i, j], "On": dates[j][5:],
                     "Days at/below onset": int((lows[i] <= on[i]).sum()), "Longest run": longest_run(lows[i] <= on[i]), "Days at/below severe": int((lows[i] <= sev[i]).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- wind and solar (hourly ensemble members -> capacity factors)
# Representative generation areas (lat, lon, relative weight). Approximate and editable: weights are rough shares of installed capacity.
SITES = {
    "PJM": dict(
        wind={"Central Illinois": (40.48, -88.99, 40), "Northern Indiana": (40.65, -87.30, 25), "NW Ohio": (40.87, -84.58, 15), "Western PA ridges": (40.00, -79.08, 10), "WV/MD ridges": (39.05, -79.20, 10)},
        solar={"Virginia": (38.47, -77.99, 35), "New Jersey": (40.22, -74.76, 15), "Ohio": (39.96, -83.00, 15), "Illinois": (39.80, -89.65, 10), "Maryland": (39.29, -76.61, 10),
               "North Carolina": (36.07, -79.79, 10), "Pennsylvania": (40.20, -76.60, 5)}, cap=dict(wind=11.0, solar=11.0), reg="PJM RTO"),
    "ERCOT": dict(
        wind={"West Texas (Abilene)": (32.45, -99.73, 45), "Panhandle": (35.20, -101.83, 35), "Gulf Coast": (27.80, -97.40, 20)},
        solar={"Far West Texas": (31.40, -103.50, 50), "Central Texas": (30.60, -98.40, 20), "South Texas": (28.50, -98.70, 30)}, cap=dict(wind=40.0, solar=35.0), reg="ERCOT"),
}


def wind_cf(v, vin=3.0, vr=12.0, vout=25.0):
    """Generic 100 m turbine curve (m/s -> 0..1): cubic ramp between cut-in and rated speed, flat to cut-out."""
    v = np.asarray(v, float)
    cf = np.where(v < vin, 0.0, np.where(v < vr, (v ** 3 - vin ** 3) / (vr ** 3 - vin ** 3), np.where(v < vout, 1.0, 0.0)))
    return np.where(np.isnan(v), np.nan, cf)


def solar_cf(ghi, pr=0.85):
    ghi = np.asarray(ghi, float)
    return np.where(np.isnan(ghi), np.nan, np.clip(ghi / 1000.0 * pr, 0, 1))


def fetch_renew(zone, mk, start, days=15):
    """Daily mean capacity factor per ensemble member for the zone: (dates, wind[member, day], solar[member, day])."""
    _, _, kind, mid = C.MODELS[mk]
    end = (start + dt.timedelta(days=days - 1)).isoformat()
    out = {}
    for fuel, var, fn in (("wind", "wind_speed_100m", wind_cf), ("solar", "shortwave_radiation", solar_cf)):
        S = SITES[zone][fuel]
        plist = [(v[0], v[1], k) for k, v in S.items()]
        w = np.array([v[2] for v in S.values()], float)
        w = w / w.sum()
        params = dict(hourly=var, timezone=C.TZ, start_date=start.isoformat(), end_date=end, models=mid)
        if fuel == "wind":
            params["wind_speed_unit"] = "ms"
        raw = C.get_multi(C.ENS, params, plist, n=3)
        h0 = raw[0].get("hourly", {})
        keys = sorted(k for k in h0 if k.startswith(var))
        if not keys:
            raise RuntimeError(f"{mk} has no {var}")
        X = np.array([[[np.nan if v is None else v for v in it["hourly"][k]] for k in keys] for it in raw], float)  # site, member, hour
        cf = fn(X)
        reg = (np.where(np.isnan(cf), 0, cf) * w[:, None, None]).sum(0) / np.where(np.isnan(cf), 0, w[:, None, None]).sum(0)  # member, hour
        nd = reg.shape[1] // 24
        daily = np.nanmean(reg[:, :nd * 24].reshape(reg.shape[0], nd, 24), axis=2)
        out[fuel] = daily
        dates = sorted({t[:10] for t in h0["time"]})[:nd]
    return dates, out["wind"], out["solar"]


def cf_frame(parts, which):
    """Per day P10 / mean / P90 and the lowest member, pooling models equally. parts: {mk: (dates, wind, solar)}."""
    n = min(len(p[0]) for p in parts.values())
    dates = next(iter(parts.values()))[0][:n]
    rows = []
    for j in range(n):
        v, w = [], []
        for _, wd, sl in parts.values():
            x = (wd if which == "wind" else sl)[:, j]
            x = x[~np.isnan(x)]
            if len(x):
                v.append(x); w.append(np.full(len(x), 1 / len(x)))
        if not v:
            continue
        v, w = np.concatenate(v), np.concatenate(w)
        rows.append({"date": dates[j], "p10": wpct(v, w, 10), "mean": float(np.average(v, weights=w)), "p90": wpct(v, w, 90), "low": float(v.min()), "high": float(v.max())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- desk strip
def desk(regs, store, mode, T, col, hours, norm_fn, thr=3.0):
    """One row per region from the saved runs: next-14-day total, vs normal, change vs run `hours` earlier, and model consensus."""
    rows = []
    sign = 1 if col == "hdd" else 1  # + change always means MORE degree-days
    up_word, dn_word = ("colder", "milder") if col == "hdd" else ("hotter", "cooler")
    Ti = T.isoformat()
    for r in regs:
        cr, pr, _ = R.pair(r, hours, store.get(r, {}), mode=mode)
        if not cr:
            continue
        bc = C.blend_daily({k: (v, {}) for k, v in cr.items()}, Ti)
        bc = bc[bc.index >= Ti]
        d14 = list(bc.index[:14])
        if len(d14) < 7:
            continue
        tot = float(bc.loc[d14, col].sum())
        bp = C.blend_daily({k: (v, {}) for k, v in pr.items()}, Ti) if pr else None
        rev = R.rev_strict(bc, bp, d14, col) if bp is not None else None
        if rev is None and bp is not None and len(d14) >= 7:  # fall back to the first 7 days if the prior run is shorter
            rev = R.rev_strict(bc, bp, d14[:7], col)
        nm = norm_fn(r)
        nv = None
        if nm:
            i = 0 if col == "hdd" else 1
            v = [nm[d[5:]][i] for d in d14 if d[5:] in nm]
            nv = sum(v) if v else None
        up = dn = flat = 0
        for mk in cr:
            if mk in pr:
                x = R.rev_strict(cr[mk], pr[mk], d14, col)
                if x is None:
                    x = R.rev_strict(cr[mk], pr[mk], d14[:7], col)
                    x = None if x is None else x * 2
                if x is None:
                    continue
                if x > thr: up += 1
                elif x < -thr: dn += 1
                else: flat += 1
        if rev is None:
            read = "No earlier run saved yet"
        elif abs(rev) < thr:
            read = "Little changed"
        else:
            read = f"{up_word.capitalize() if rev > 0 else dn_word.capitalize()} {rev:+.0f} DD vs {hours}h run"
            if up + dn + flat:
                read += f" ({up if rev > 0 else dn} of {up + dn + flat} models agree)"
        rows.append({"Region": r, "Next 14d": tot, "vs 30Y": None if nv is None else tot - nv, f"Δ vs {hours}h run": rev,
                     f"Models {up_word}": up, f"Models {dn_word}": dn, "Flat": flat, "Read": read})
    return pd.DataFrame(rows)
