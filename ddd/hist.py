"""One-time history store (no Streamlit): 1991-to-date daily temperature, precipitation and snowfall per city, plus AO/NAO/PNA and ONI history.

The snapshot job fills data/hist/ a few cities per run (so Open-Meteo's rate limit is respected), then only tops up the tail when it is more than
STALE_DAYS old. The newest weeks come from data/obs.json, so pages never download history themselves.
"""
from __future__ import annotations
import json, time, datetime as dt
import numpy as np, pandas as pd
from . import core as C, pre as PRE, analog as AN

START = "1991-01-01"
STALE_DAYS = 10  # (monthly job, so the gap to data/obs.json stays covered) re-extend a city's file when its last day is older than this


def _dir():
    d = C.DATA / "hist" / "city"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(city):
    return C.DATA / "hist" / "city" / f"{C.slug(city)}.json"


def load_city(city):
    f = _path(city)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except Exception:
        return None


def status(T):
    """(cities saved, cities total, oldest 'through' date among saved)"""
    cs = PRE.all_cities()
    got = [load_city(c) for c in cs]
    got = [g for g in got if g]
    return len(got), len(cs), min((g["through"] for g in got), default=None)


# ---------------------------------------------------------------- fetching
def _fetch(city, start, end, tries=3):
    lat, lon = C.CITIES[city]
    prm = dict(latitude=lat, longitude=lon, start_date=start, end_date=end, daily="temperature_2m_mean,precipitation_sum,snowfall_sum",
               temperature_unit="fahrenheit", precipitation_unit="inch", timezone=C.TZ)
    err = None
    for i in range(tries):
        try:
            raw = C.get(C.ARCH, prm, tries=1)
            raw = raw[0] if isinstance(raw, list) else raw
            return raw["daily"]
        except Exception as e:
            err = e
            time.sleep(65 if "limit" in str(e).lower() else 5)  # a per-minute limit clears after a minute
    raise err


def _clean(v, nd):
    return [None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd) for x in v]


def _write(city, base):
    _dir()
    _path(city).write_text(json.dumps(base))


def build_city(city, T):
    end = (T - dt.timedelta(days=6)).isoformat()
    d = _fetch(city, START, end)
    _write(city, dict(city=city, **{"from": d["time"][0], "through": d["time"][-1]}, t=_clean(d["temperature_2m_mean"], 1), p=_clean(d["precipitation_sum"], 2), s=_clean(d["snowfall_sum"], 2)))


def extend_city(city, T):
    b = load_city(city)
    start = (dt.date.fromisoformat(b["through"]) + dt.timedelta(days=1)).isoformat()
    end = (T - dt.timedelta(days=6)).isoformat()
    if start > end:
        return
    d = _fetch(city, start, end)
    b["t"] += _clean(d["temperature_2m_mean"], 1)
    b["p"] += _clean(d["precipitation_sum"], 2)
    b["s"] += _clean(d["snowfall_sum"], 2)
    b["through"] = d["time"][-1]
    _write(city, b)


def build_step(T, budget=8, max_seconds=15 * 60, log=print):
    """Fetch up to `budget` missing or stale cities. Safe to call every run; does nothing once everything is current."""
    t0 = time.time()
    todo = []
    for c in PRE.all_cities():
        b = load_city(c)
        if b is None:
            todo.append((c, "build"))
        elif (T - dt.date.fromisoformat(b["through"])).days > STALE_DAYS:
            todo.append((c, "extend"))
    done = 0
    for c, what in todo[:budget]:
        if time.time() - t0 > max_seconds:
            break
        try:
            (build_city if what == "build" else extend_city)(c, T)
            done += 1
            log("hist", what, c, flush=True)
        except Exception as e:
            log("hist FAILED", c, str(e)[:80], flush=True)
            if "daily" in str(e).lower():  # Open-Meteo's daily quota is used up: stop, a later run resumes
                break
        time.sleep(15)
    return done, max(0, len(todo) - done)


def indices_step(T, log=print):
    """AO / NAO / PNA daily history (once) and the ONI table (monthly refresh)."""
    d = C.DATA / "hist"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "indices.json"
    if not f.exists():
        out = {}
        for k in AN.IDX_NAMES:
            try:
                s = AN.fetch_index_history(k)
                s = s[s.index >= START]
                full = s.reindex(pd.date_range(START, s.index[-1]))
                out[k] = {"from": START, "v": _clean(full.values, 3)}
            except Exception as e:
                log("hist idx FAILED", k, str(e)[:60], flush=True)
        if out:
            f.write_text(json.dumps(out))
            log("hist indices saved", list(out), flush=True)
    g = d / "oni.json"
    try:  # this step only runs in the monthly job (file times can't be used: a fresh checkout makes every file look new)
        tab = AN.fetch_oni_table()
        g.write_text(json.dumps({f"{y}-{m}": v for (y, m), v in tab.items()}))
        log("hist oni saved", len(tab), flush=True)
    except Exception as e:
        log("hist oni FAILED", str(e)[:60], flush=True)


# ---------------------------------------------------------------- reading (used by the app)
def load_indices():
    f = C.DATA / "hist" / "indices.json"
    if not f.exists():
        return {}
    j = json.loads(f.read_text())
    out = {}
    for k, v in j.items():
        out[k] = pd.Series(np.array(v["v"], dtype=float), index=pd.date_range(v["from"], periods=len(v["v"])))
    return out


def load_oni():
    f = C.DATA / "hist" / "oni.json"
    if not f.exists():
        return None
    return {tuple(int(x) for x in k.split("-")): v for k, v in json.loads(f.read_text()).items()}


def latest_oni():
    """('SON 2026', value) from the saved table, or None."""
    t = load_oni()
    if not t:
        return None
    y, m = max(t)
    return f"{AN.SEASONS[m - 1]} {y}", t[(y, m)]


def city_frame(city, obs, T):
    """Daily t / p / s for one city from 1991 to yesterday: the saved base plus the newer days from obs.json (base wins where they overlap)."""
    b = load_city(city)
    if not b:
        return None
    idx = pd.date_range(b["from"], b["through"]).strftime("%Y-%m-%d")
    df = pd.DataFrame({"t": np.array(b["t"], dtype=float), "p": np.array(b["p"], dtype=float), "s": np.array(b["s"], dtype=float)}, index=idx)
    if obs and city in obs.get("cities", {}):
        o = pd.DataFrame({"t": pd.Series(obs["cities"][city], dtype=float), "p": pd.Series((obs.get("precip") or {}).get(city, {}), dtype=float),
                          "s": pd.Series((obs.get("snow") or {}).get(city, {}), dtype=float)})
        o = o[o.index > b["through"]]
        df = pd.concat([df, o])
    df = df[df.index < T.isoformat()]
    full = pd.date_range(df.index[0], T - dt.timedelta(days=1)).strftime("%Y-%m-%d")
    return df.reindex(full)


def region_dd(reg, mode, T, obs):
    """Weighted daily HDD/CDD since 1991, or None until every city of the region is saved."""
    fr = [city_frame(c, obs, T) for c in C.cities(reg)]
    if any(f is None for f in fr):
        return None
    idx = fr[0].index
    X = np.array([f.reindex(idx)["t"].values for f in fr], float)[:, None, :]
    _, h, c_ = C.weigh(X, C.wvec(reg, mode))
    return pd.DataFrame({"hdd": h[0], "cdd": c_[0]}, index=idx)


def region_wx(reg, mode, T, obs):
    """Weighted daily precipitation and snowfall (inches) from the 4 heaviest-weighted cities of the region, or None."""
    w = C.wvec(reg, mode)
    cs = C.cities(reg)
    top = list(np.argsort(-w)[:4])
    fr = [city_frame(cs[i], obs, T) for i in top]
    if any(f is None for f in fr):
        return None
    idx = fr[0].index
    ww = (w[top] / w[top].sum())[:, None]
    out = {}
    for key, nm in (("p", "precip"), ("s", "snow")):
        X = np.array([f.reindex(idx)[key].values for f in fr], float)
        ok = ~np.isnan(X)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[nm] = (np.where(ok, X, 0) * ww).sum(0) / np.where(ok, ww, 0).sum(0)
    return pd.DataFrame(out, index=idx)
