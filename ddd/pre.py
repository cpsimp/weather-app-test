"""Precomputed data written by the snapshot job (no Streamlit). The app reads these files when they are fresh and falls back to live downloads otherwise.

data/pre/odds.json    ensemble member totals per period (for the odds tables)
data/pre/weeks.json   weekly totals, P10 / P90 and tail odds per model (for the Models page)
data/pre/spread.json  ensemble spread per region (for the Summary page)
data/pre/extras.json  daily lows/highs, gas basins, events + alerts, indices, wind & solar
data/obs.json         observed daily mean temperature per city (shared by the scorecard and the storage-week tables)
"""
from __future__ import annotations
import json, datetime as dt
import numpy as np, pandas as pd
from . import core as C, trader as TR, spread as SP

PERIODS = {"Days 1-7": (0, 7), "Days 8-14": (7, 14), "Days 1-14": (0, 14), "Days 15-21": (14, 21), "Days 22-28": (21, 28), "Days 1-28": (0, 28)}
ODDS_MODELS = ("ecens", "aifs", "gefs", "geps")
ZONES = ("PJM", "ERCOT")
RENEW_MODELS = ("ecens", "aifs", "gefs")


def _dir():
    d = C.DATA / "pre"
    d.mkdir(parents=True, exist_ok=True)
    return d


def clean(x):
    """JSON-safe: numpy -> python, NaN -> None."""
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else round(float(x), 3)
    if isinstance(x, np.integer):
        return int(x)
    return x


def arr(x):
    return np.array(x, dtype=float)


# ---------------------------------------------------------------- odds (member totals)
def member_periods(Tw, H, Cd):
    """{period: {hdd: [per-member totals], cdd: [...]}} for members that cover the whole period."""
    out = {}
    for lab, (a, b) in PERIODS.items():
        if Tw.shape[1] < b:
            continue
        keep = ~np.isnan(Tw[:, a:b]).any(1)
        if keep.sum() < 5:
            continue
        out[lab] = {"hdd": [round(float(v), 1) for v in H[keep, a:b].sum(1)], "cdd": [round(float(v), 1) for v in Cd[keep, a:b].sum(1)]}
    return out


def write_odds(odds, T, now):
    """odds: {mode: {reg: {mk: member_periods}}}"""
    (_dir() / "odds.json").write_text(json.dumps(dict(T=T.isoformat(), run=now.isoformat(), data=odds)))


def write_weeks(weeks, T, now):
    """weeks: {mode: {reg: {mk: weekly stats}}} as returned by core.stats, for the Models page."""
    (_dir() / "weeks.json").write_text(json.dumps(clean(dict(T=T.isoformat(), run=now.isoformat(), data=weeks))))


def write_spread(members, T, now):
    """members: {mode: {reg: {mk: (days, (Tw, H, Cd))}}}. Saves the results for the Summary page, not the members."""
    data = {md: {reg: SP.build(E) for reg, E in regs.items() if E} for md, regs in members.items()}
    (_dir() / "spread.json").write_text(json.dumps(clean(dict(T=T.isoformat(), run=now.isoformat(), data=data)), separators=(",", ":")))


def pooled_from(models, lab, col):
    """Same pooling as trader.pooled (each model equal weight) from stored member totals: (vals, wts, used)."""
    vals, wts, used = [], [], []
    for mk, per in models.items():
        if lab in per:
            x = np.array(per[lab][col], float)
            if len(x):
                vals.append(x); wts.append(np.full(len(x), 1 / len(x))); used.append(mk)
    if not vals:
        return None, None, []
    return np.concatenate(vals), np.concatenate(wts), used


# ---------------------------------------------------------------- observed temperatures
def all_cities():
    return list(dict.fromkeys(c for r in C.REG for c in C.cities(r)))


def fetch_obs(T, since, prev=None):
    """Daily mean temperature, precipitation and snowfall per city from `since` to yesterday (archive, then the forecast API's past days for the newest week).
    With `prev` (the saved obs.json) only days that became final since the last run are pulled from the archive, plus the newest week; older days are kept as stored."""
    cs = all_cities()
    P = [(*C.CITIES[c], c) for c in cs]
    VARS = ("temperature_2m_mean", "precipitation_sum", "snowfall_sum")
    base = dict(daily=",".join(VARS), temperature_unit="fahrenheit", precipitation_unit="inch", timezone=C.TZ)
    arch_end = T - dt.timedelta(days=6)
    fin = prev.get("final") if prev and prev.get("from", "9") <= since.isoformat() and all(c in prev.get("cities", {}) for c in cs) else None
    arch_start = max(since, dt.date.fromisoformat(fin) + dt.timedelta(days=1)) if fin else since
    series = {v: [[] for _ in cs] for v in VARS}
    raws = []
    if arch_start <= arch_end:
        raws.append(C.get_multi(C.ARCH, dict(base, start_date=arch_start.isoformat(), end_date=arch_end.isoformat()), P))
    raws.append(C.get_multi(C.FCST, dict(base, past_days=7, forecast_days=1), P))
    for raw in raws:
        for i, it in enumerate(raw):
            for v in VARS:
                series[v][i].append(pd.Series(it["daily"][v], index=it["daily"]["time"], dtype=float))
    res = {v: {} for v in VARS}
    for v in VARS:
        for c, parts in zip(cs, series[v]):
            s = pd.concat(parts)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            s = s[(s.index < T.isoformat()) & (s.index >= arch_start.isoformat())]
            new = {d: (None if np.isnan(x) else round(float(x), 2 if v != "temperature_2m_mean" else 1)) for d, x in s.items()}
            if fin:  # keep the stored final days, replace everything from the first re-fetched day on
                key = {"temperature_2m_mean": "cities", "precipitation_sum": "precip", "snowfall_sum": "snow"}[v]
                old = {d: x for d, x in prev[key].get(c, {}).items() if d <= fin}
                old.update(new)
                new = old
            res[v][c] = new
    final = max(fin, arch_end.isoformat()) if fin else arch_end.isoformat()
    if arch_end < since:
        final = None
    out = dict(T=T.isoformat(), **{"from": since.isoformat(), "through": (T - dt.timedelta(days=1)).isoformat()},
               cities=res["temperature_2m_mean"], precip=res["precipitation_sum"], snow=res["snowfall_sum"])
    if final:
        out["final"] = final
    return out


def write_obs(obs):
    (C.DATA / "obs.json").write_text(json.dumps(obs))


def actual_from_obs(reg, start_iso, mode, T, obs):
    """Weighted observed HDD/CDD from the saved city temperatures, or None if the file doesn't cover the request."""
    if not obs or obs.get("from", "9") > start_iso or obs.get("through", "0") < (T - dt.timedelta(days=1)).isoformat():
        return None
    cs = C.cities(reg)
    if any(c not in obs["cities"] for c in cs):
        return None
    days = sorted(set().union(*[set(obs["cities"][c]) for c in cs]))
    days = [d for d in days if start_iso <= d < T.isoformat()]
    if not days:
        return None
    X = np.array([[np.nan if obs["cities"][c].get(d) is None else obs["cities"][c][d] for d in days] for c in cs], float)[:, None, :]
    _, h, c_ = C.weigh(X, C.wvec(reg, mode))
    return pd.DataFrame({"hdd": h[0], "cdd": c_[0]}, index=days)


# ---------------------------------------------------------------- extras
def _ext_all(T):
    """Daily low / high spread for every region. Each city is downloaded once per model and shared by the regions that use it."""
    cs = all_cities()
    got = {}
    for mk in ("ecens", "gefs"):
        try:
            got[mk] = TR.fetch_minmax([(*C.CITIES[c], c) for c in cs], mk, T)
        except Exception as e:
            print("pre ext", mk, str(e)[:80], flush=True)
    if not got:
        raise RuntimeError("no model returned daily lows and highs")
    out = {}
    for reg in C.REG:
        ix = [cs.index(c) for c in C.cities(reg)]
        w = {mk: (t, TR.weigh_minmax(reg, mn[ix], mx[ix])) for mk, (t, mn, mx) in got.items()}
        out[reg] = {m: {k: TR.extremes_frame({mk: (t, *v[m]) for mk, (t, v) in w.items()}, hot).to_dict("records") for k, hot in (("low", False), ("high", True))} for m in C.MODES}
    return out


def _events_all():
    cs = all_cities()
    day = dict(zip(cs, C.fetch_event_daily([(*C.CITIES[c], c) for c in cs])))
    out = {}
    for reg in C.REG:
        fx, al = C.fetch_events(reg, [day[c] for c in C.cities(reg)])
        out[reg] = {"fx": fx.to_dict("records"), "al": al}
    return out


def _renew(job):
    zone, mk, start = job
    d, w, s = TR.fetch_renew(zone, mk, start)
    return zone, mk, {"dates": list(d), "wind": w, "solar": s}


def build_extras(T, now, log=print):
    """Each section is independent: one failure leaves the others (and the app's live fallback) intact."""
    ex = {"T": T.isoformat(), "run": now.isoformat()}
    secs = {}

    def sec(name, fn):
        try:
            ex[name] = fn()
            secs[name] = "ok"
        except Exception as e:
            secs[name] = f"failed: {str(e)[:80]}"
        log("pre", name, secs[name], flush=True)

    def basins():
        t, lows, snow, gust = TR.fetch_basins()
        return {"t": t, "lows": lows, "snow": snow, "gust": gust}

    def idx():
        series, errs = {}, []
        for k in C.IDX:
            try:
                series[k] = C.fetch_index(k).to_dict()
            except Exception as e:
                errs.append(str(e)[:60])
        if not series:
            raise RuntimeError("; ".join(errs))
        return {"series": series}

    def renew():
        out = {}
        jobs = [(z, mk, T) for z in ZONES for mk in RENEW_MODELS]
        for j in jobs:
            try:
                z, mk, v = _renew(j)
                out.setdefault(z, {})[mk] = v
            except Exception as e:
                log("pre renew", j[0], j[1], str(e)[:60])
        if not out:
            raise RuntimeError("no zone returned data")
        return out

    sec("ext", lambda: _ext_all(T))
    sec("events", _events_all)
    sec("basins", basins)
    sec("idx", idx)
    sec("renew", renew)
    ex["status"] = secs
    (_dir() / "extras.json").write_text(json.dumps(clean(ex)))
    return secs
