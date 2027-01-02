"""Forecast maps (no Streamlit): a ~1.5 degree grid over the lower 48 with ECMWF and GFS daily forecasts, plus coarse EC 46-day weekly degree-days for weeks 3-6.

The snapshot job writes data/maps/grid.json (and data/maps/states.json once). The page interpolates the grid points onto a fine lattice and draws it.
"""
from __future__ import annotations
import json, time, datetime as dt
import numpy as np
from . import core as C

# rough lower-48 outline and Great Lakes (used for the land mask; state lines are drawn on top when available)
US = [(-124.7, 48.4), (-123.0, 48.3), (-122.8, 49.0), (-95.2, 49.0), (-95.1, 49.4), (-94.6, 48.7), (-93.0, 48.6), (-91.5, 48.1), (-89.6, 48.0), (-88.4, 48.3), (-84.8, 46.9), (-84.0, 46.0), (-83.5, 45.6), (-82.5, 45.3), (-82.4, 43.0), (-83.1, 42.0), (-82.7, 41.7), (-80.5, 42.0), (-79.0, 42.8), (-79.0, 43.3), (-76.5, 43.6), (-76.2, 44.2), (-75.0, 45.0), (-71.5, 45.0), (-70.8, 45.3), (-70.3, 46.5), (-69.2, 47.4), (-68.2, 47.3), (-67.8, 47.1), (-67.8, 45.7), (-67.0, 44.8), (-68.5, 44.2), (-70.0, 43.7), (-70.7, 42.9), (-70.6, 42.0), (-70.0, 41.8), (-71.5, 41.3), (-73.7, 40.9), (-74.0, 40.5), (-74.1, 39.7), (-74.9, 38.9), (-75.5, 38.0), (-75.9, 37.0), (-76.0, 36.8), (-75.5, 35.5), (-76.5, 34.7), (-78.0, 33.9), (-79.2, 33.2), (-80.8, 32.0), (-81.4, 30.7), (-81.2, 29.5), (-80.5, 28.2), (-80.0, 26.8), (-80.2, 25.5), (-81.1, 25.1), (-81.8, 26.2), (-82.7, 27.8), (-82.8, 29.0), (-84.0, 30.0), (-85.3, 29.7), (-86.5, 30.3), (-88.0, 30.3), (-89.2, 30.2), (-89.4, 29.0), (-91.0, 29.2), (-92.5, 29.6), (-94.0, 29.6), (-95.0, 29.0), (-96.5, 28.3), (-97.3, 27.0), (-97.2, 25.9), (-99.1, 26.4), (-99.5, 27.5), (-100.5, 28.8), (-101.4, 29.8), (-102.4, 29.8), (-103.2, 29.0), (-104.5, 29.7), (-106.5, 31.8), (-108.2, 31.8), (-108.2, 31.3), (-111.1, 31.3), (-114.8, 32.5), (-117.1, 32.5), (-117.3, 33.1), (-118.5, 34.0), (-120.5, 34.5), (-121.9, 36.6), (-122.5, 37.8), (-123.8, 39.5), (-124.3, 40.4), (-124.1, 42.0), (-124.5, 43.0), (-124.1, 46.2), (-124.7, 48.4)]
LAKES = [[(-92.1, 46.7), (-90.0, 46.6), (-88.0, 47.4), (-85.0, 46.7), (-84.6, 46.7), (-85.0, 47.6), (-86.5, 48.8), (-88.5, 48.8), (-90.5, 48.2), (-92.1, 46.9)],
         [(-87.8, 41.7), (-87.0, 41.7), (-86.3, 42.4), (-86.2, 43.7), (-86.5, 44.8), (-85.5, 45.8), (-84.8, 45.8), (-85.4, 44.9), (-87.0, 44.7), (-87.9, 43.0)],
         [(-84.0, 45.7), (-83.4, 45.0), (-83.3, 44.2), (-82.6, 43.9), (-82.4, 43.0), (-81.7, 43.3), (-81.7, 44.8), (-81.0, 45.8), (-82.5, 46.2), (-84.0, 46.0)],
         [(-83.5, 41.7), (-82.5, 41.4), (-81.2, 41.8), (-79.8, 42.2), (-78.9, 42.9), (-80.0, 42.7), (-81.5, 42.6), (-83.0, 42.1)],
         [(-79.8, 43.3), (-78.0, 43.3), (-76.3, 43.5), (-76.2, 44.1), (-77.6, 43.9), (-79.2, 43.7)]]
STATE_URLS = ["https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json",
              "https://raw.githubusercontent.com/python-visualization/folium/main/examples/data/us-states.json"]
STEP = 1.5
FINE = 0.25
LON0, LON1, LAT0, LAT1 = -125.0, -66.0, 24.0, 50.0
MODELS = {"ecmwf": "ecmwf_ifs025", "gfs": "gfs_seamless"}
DAILY = {"tmean": "temperature_2m_mean", "tmin": "temperature_2m_min", "precip": "precipitation_sum", "snow": "snowfall_sum", "gust": "wind_gusts_10m_max"}
ROUND = {"tmean": 1, "tmin": 1, "precip": 2, "snow": 2, "gust": 0}
MAPS_EVERY_H = 20  # rebuild a map when it is older than this: once a day, and a late or failed run is made up by the next one
GRID_MAX_H = 26  # a grid this old is built before the small maps
GRID_MINUTES = 27  # what the grid needs at Open-Meteo's per-minute limit


def _dir():
    d = C.DATA / "maps"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- geometry
def in_poly(lon, lat, poly):
    """Vectorised ray casting. lon, lat: arrays of the same shape."""
    x, y = np.asarray(lon, float), np.asarray(lat, float)
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= cond & (x < xin)
    return inside


def land_mask(lon, lat):
    m = in_poly(lon, lat, US)
    for L in LAKES:
        m &= ~in_poly(lon, lat, L)
    return m


def grid_points():
    """[(lat, lon)] lattice points inside the outline or within ~1.2 degrees of it (so coastal cells are covered)."""
    lons = np.arange(-124.5, -66.0, STEP)
    lats = np.arange(24.5, 49.6, STEP)
    LO, LA = np.meshgrid(lons, lats)
    inside = land_mask(LO, LA)
    near = np.zeros(LO.shape, bool)
    pv = np.array(US)
    for i, j in zip(*np.where(~inside)):
        d = np.hypot((pv[:, 0] - LO[i, j]) * np.cos(np.radians(LA[i, j])), pv[:, 1] - LA[i, j]).min()
        near[i, j] = d <= 1.2
    sel = inside | near
    return [(round(float(LA[i, j]), 2), round(float(LO[i, j]), 2)) for i, j in zip(*np.where(sel))]


def fine_lattice():
    lons = np.arange(LON0, LON1 + FINE / 2, FINE)
    lats = np.arange(LAT0, LAT1 + FINE / 2, FINE)
    return lons, lats


def idw(plat, plon, vals, glon, glat, k=8, power=2.0):
    """Inverse-distance-weighted interpolation of scattered points onto a lattice (numpy only). Returns array [len(glat), len(glon)]."""
    plat, plon, vals = np.asarray(plat, float), np.asarray(plon, float), np.asarray(vals, float)
    ok = ~np.isnan(vals)
    plat, plon, vals = plat[ok], plon[ok], vals[ok]
    LO, LA = np.meshgrid(glon, glat)
    q_lon, q_lat = LO.ravel(), LA.ravel()
    out = np.empty(q_lon.shape)
    kk = min(k, len(vals))
    for s in range(0, len(q_lon), 4000):
        a, b = q_lon[s:s + 4000, None], q_lat[s:s + 4000, None]
        d = np.hypot((a - plon[None, :]) * np.cos(np.radians(b)), b - plat[None, :])
        idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        dd = np.take_along_axis(d, idx, 1)
        w = 1.0 / np.maximum(dd, 0.05) ** power
        out[s:s + 4000] = (w * vals[idx]).sum(1) / w.sum(1)
    return out.reshape(LO.shape)


def blur(z, n=2):
    """Light smoothing (3x3 mean) applied n times, edge-padded."""
    z = z.copy()
    for _ in range(n):
        p = np.pad(z, 1, mode="edge")
        z = sum(p[i:i + z.shape[0], j:j + z.shape[1]] for i in range(3) for j in range(3)) / 9.0
    return z


# ---------------------------------------------------------------- job side: downloads
def _get(url, params, tries=3):
    """C.get with a patient wait when Open-Meteo's per-minute limit is hit."""
    err = None
    for _ in range(tries):
        try:
            return C.get(url, params, tries=1)
        except C.QuotaError:
            raise
        except Exception as e:
            err = e
            if "daily" in str(e).lower():
                break
            print("maps retry", str(e)[:80], flush=True)
            time.sleep(65 if "limit" in str(e).lower() else 5)
    raise err


def _chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def _fetch_model(pts, model_id, T, log=print, pause=10):
    """Daily forecast for every grid point from one model: {var: [[16 days] per point]}."""
    out = {k: [] for k in DAILY}
    base = dict(daily=",".join(DAILY.values()), temperature_unit="fahrenheit", precipitation_unit="inch", wind_speed_unit="mph", timezone=C.TZ, forecast_days=16, models=model_id)
    dates = None
    for ch in _chunks(pts, 40):
        raw = _get(C.FCST, dict(base, **C._loc(ch)))
        raw = raw if isinstance(raw, list) else [raw]
        for it in raw:
            d = it["daily"]
            dates = dates or d["time"]
            for k, v in DAILY.items():
                out[k].append(d.get(v) or [None] * len(d["time"]))
        time.sleep(pause)
    return dates, out


def _round_rows(rows, nd):
    return [[None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd) for x in r] for r in rows]


def fetch_weekly_seasonal(pts, T, log=print, pause=5):
    """EC 46-day ensemble: weekly HDD/CDD totals for weeks 3-6 at coarse points. Returns {'pts': [...], 'hdd': {3: [...], ...}, 'cdd': {...}} or None."""
    start = T
    end = (T + dt.timedelta(days=45)).isoformat()
    base = dict(temperature_unit="fahrenheit", timezone=C.TZ, daily="temperature_2m_max,temperature_2m_min")
    got_pts, hdd, cdd = [], {w: [] for w in (3, 4, 5, 6)}, {w: [] for w in (3, 4, 5, 6)}
    for ch in _chunks(pts, 4):
        try:
            try:
                raw = _get(C.SEAS, dict(base, start_date=start.isoformat(), end_date=end, **C._loc(ch)))
            except Exception:
                raw = _get(C.SEAS, dict(base, forecast_days=46, **C._loc(ch)))
            raw = raw if isinstance(raw, list) else [raw]
            times, A = C.members(raw)  # [point, member, day] in F
            i0 = times.index(start.isoformat()) if start.isoformat() in times else 0
            for pi, p in enumerate(ch):
                X = A[pi]  # [member, day]
                dh = np.clip(65 - X, 0, None).mean(0)
                dc = np.clip(X - 65, 0, None).mean(0)
                row_h, row_c = {}, {}
                for w in (3, 4, 5, 6):
                    a, b = i0 + 7 * (w - 1), i0 + 7 * w
                    seg_h, seg_c = dh[a:b], dc[a:b]
                    ok = len(seg_h) == 7 and not np.isnan(seg_h).any()
                    row_h[w] = float(seg_h.sum()) if ok else None
                    row_c[w] = float(seg_c.sum()) if ok else None
                got_pts.append(p)
                for w in (3, 4, 5, 6):
                    hdd[w].append(None if row_h[w] is None else round(row_h[w], 1))
                    cdd[w].append(None if row_c[w] is None else round(row_c[w], 1))
        except Exception as e:
            log("maps seasonal chunk failed", str(e)[:70], flush=True)
        time.sleep(pause)
    if len(got_pts) < max(8, len(pts) // 2):
        return None
    return dict(pts=got_pts, hdd=hdd, cdd=cdd)


def fetch_states(log=print):
    """State boundary lines from a public GeoJSON (once). Returns [[[lon, lat], ...], ...] or None."""
    for u in STATE_URLS:
        try:
            r = C.requests.get(u, timeout=60)
            r.raise_for_status()
            gj = r.json()
            lines = []
            for f in gj["features"]:
                g = f["geometry"]
                polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
                for poly in polys:
                    for ring in poly:
                        pts = [[round(x, 2), round(y, 2)] for x, y in ring]
                        if all(LON0 <= x <= LON1 and LAT0 <= y <= LAT1 for x, y in pts[:3]):
                            lines.append(pts)
            if len(lines) > 30:
                return lines
        except Exception as e:
            log("maps states failed", u[-40:], str(e)[:50], flush=True)
    return None


def ens_ok(E):
    """Enough of the country to draw a probability map from? (A run that is cut short only has part of it.)"""
    return bool(E) and len(E["pts"]) >= 0.8 * len(norm_points())


def due(now):
    """Which maps to build this run, in order: each about once a day, or when its file is missing, unreadable or incomplete.
    The two small ones go first. The grid takes most of the job's time, so it waits for a later run when too little is left, but never beyond GRID_MAX_H."""
    age = {}
    for k in ("ens", "z500", "grid"):
        try:
            d = json.loads((C.DATA / "maps" / f"{k}.json").read_text())
            age[k] = (now - dt.datetime.fromisoformat(d["run"])).total_seconds() / 3600 if k != "ens" or ens_ok(d) else np.inf
        except Exception:
            age[k] = np.inf
    todo = [k for k in age if age[k] >= MAPS_EVERY_H]
    return sorted(todo, key=lambda k: k != "grid") if age["grid"] >= GRID_MAX_H else todo


def build_due(T, now, log=print):
    """Build what is due. A map that fails keeps its previous file and is tried again by the next run; the others are not affected. Raises if any failed."""
    todo, res = due(now), {}
    for k in todo:
        left = C.JOB["deadline"] - time.time() if C.JOB["deadline"] else np.inf
        if k == "grid" and k != todo[0] and left < GRID_MINUTES * 60:
            res[k] = "left for the next run"
            continue
        try:
            if k == "grid":
                res[k] = str(build(T, now, log))
            else:
                d = fetch_ens(T, log) if k == "ens" else fetch_z500(T, log)
                (_dir() / f"{k}.json").write_text(json.dumps(d))
                res[k] = "ok"
        except Exception as e:
            res[k] = f"failed: {str(e)[:70]}"
        log("maps", k, res[k], flush=True)
    if any(v.startswith("failed") for v in res.values()):
        raise RuntimeError("; ".join(f"{k} {v}" for k, v in res.items()))
    return ", ".join(f"{k} {v}" for k, v in res.items()) or "not due"


def build(T, now, log=print):
    pts = grid_points()
    out = dict(T=T.isoformat(), run=now.isoformat(), pts=[list(p) for p in pts], models={}, status={})
    for key, mid in MODELS.items():
        try:
            dates, data = _fetch_model(pts, mid, T, log)
            out["dates"] = out.get("dates") or dates
            out["models"][key] = {k: _round_rows(v, ROUND[k]) for k, v in data.items()}
            out["status"][key] = "ok"
        except Exception as e:
            out["status"][key] = f"failed: {str(e)[:70]}"
        log("maps", key, out["status"][key], flush=True)
    if len(out["models"]) < len(MODELS):
        try:
            old = json.loads((_dir() / "grid.json").read_text())
            keep = len(old["models"]) == len(MODELS) and now - dt.datetime.fromisoformat(old["run"]) < dt.timedelta(hours=48)
        except Exception:
            keep = False
        if keep or not out["models"]:  # a complete grid from yesterday beats half of today's
            raise RuntimeError("; ".join(f"{k} {v}" for k, v in out["status"].items()))
    coarse = [p for p in pts if round((p[0] - 24.5) / STEP) % 4 == 0 and round((p[1] + 124.5) / STEP) % 4 == 0]
    try:
        out["seasonal"] = fetch_weekly_seasonal(coarse, T, log)
        out["status"]["seasonal"] = "ok" if out["seasonal"] else "too few points"
    except Exception as e:
        out["seasonal"] = None
        out["status"]["seasonal"] = f"failed: {str(e)[:70]}"
    log("maps seasonal", out["status"]["seasonal"], flush=True)
    (_dir() / "grid.json").write_text(json.dumps(out))
    sf = _dir() / "states.json"
    if not sf.exists():
        lines = fetch_states(log)
        if lines:
            sf.write_text(json.dumps(dict(lines=lines)))
    return out["status"]


# ---------------------------------------------------------------- app side: turning the stored grid into a field
def _arr(M, model, var):
    v = M["models"].get(model, {}).get(var)
    if not v:
        return None
    A = np.array([[np.nan if x is None else x for x in r] for r in v], float)
    return A if not np.isnan(A).all() else None


def daily_field(M, var, model="Blend"):
    """[points, days] for one variable. 'HDD'/'CDD' are derived from tmean. model: Blend (mean of ECMWF and GFS), ECMWF, GFS."""
    keys = ["ecmwf", "gfs"] if model == "Blend" else [model.lower()]
    mats = []
    for k in keys:
        if var in ("hdd", "cdd"):
            t = _arr(M, k, "tmean")
            if t is not None:
                mats.append(np.clip(65 - t, 0, None) if var == "hdd" else np.clip(t - 65, 0, None))
        else:
            a = _arr(M, k, var)
            if a is not None:
                mats.append(a)
    if not mats:
        return None
    n = min(m.shape[1] for m in mats)
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack([m[:, :n] for m in mats]), axis=0)


def reduce(A, a, b, how):
    """Aggregate days a..b-1 of A[points, days]; NaN where more than 20% of the days are missing."""
    seg = A[:, a:b]
    if seg.shape[1] < (b - a) * 0.8:
        return np.full(A.shape[0], np.nan)
    ok = (~np.isnan(seg)).mean(1) >= 0.8
    with np.errstate(all="ignore"):
        v = {"sum": np.nansum, "min": np.nanmin, "max": np.nanmax, "mean": np.nanmean}[how](seg, axis=1)
        if how == "sum" and seg.shape[1] < (b - a):  # fewer days than asked: scale up
            v = v * (b - a) / seg.shape[1]
    return np.where(ok, v, np.nan)


# ================================================================ phase 2: normals, ensemble probabilities, 500 mb
NORM_YEARS = (2011, 2025)   # recent 15-year daily normal; matches the file already stored in the repo (changing this rebuilds it)
NORM_PER_RUN = 4
ENS_MODEL = "ecmwf_ifs025"
Z_LATS = np.arange(20, 70.1, 5.0)
Z_LONS = np.arange(-170, -49.9, 5.0)
_LEAP = dt.date(2024, 1, 1)


def doy_index(d):
    """0..365 index of a date's month/day (Feb 29 has its own slot)."""
    return (dt.date(2024, d.month, d.day) - _LEAP).days


def idw_pts(plat, plon, vals, qlat, qlon, k=8, power=2.0):
    """IDW from scattered points to scattered query points (numpy only)."""
    plat, plon, vals = np.asarray(plat, float), np.asarray(plon, float), np.asarray(vals, float)
    ok = ~np.isnan(vals)
    plat, plon, vals = plat[ok], plon[ok], vals[ok]
    qlat, qlon = np.asarray(qlat, float)[:, None], np.asarray(qlon, float)[:, None]
    d = np.hypot((qlon - plon[None, :]) * np.cos(np.radians(qlat)), qlat - plat[None, :])
    kk = min(k, len(vals))
    idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    dd = np.take_along_axis(d, idx, 1)
    w = 1.0 / np.maximum(dd, 0.05) ** power
    return (w * vals[idx]).sum(1) / w.sum(1)


def norm_points():
    """Every third lattice point (4.5 degree spacing), where daily normals are stored (52 points)."""
    return [p for p in grid_points() if round((p[0] - 24.5) / STEP) % 3 == 0 and round((p[1] + 124.5) / STEP) % 3 == 0]


def _smooth_circ(a, n=11):
    a = np.asarray(a, float)
    h = n // 2
    return np.mean([np.roll(a, s) for s in range(-h, h + 1)], axis=0)


def _norm_from_series(times, temps):
    """Daily mean temps -> smoothed day-of-year normals of temperature, HDD and CDD (366 values each)."""
    t = np.array([np.nan if x is None else x for x in temps], float)
    idx = np.array([doy_index(dt.date.fromisoformat(x)) for x in times])
    out = {}
    for name, f in (("t", t), ("h", np.clip(65 - t, 0, None)), ("c", np.clip(t - 65, 0, None))):
        m = np.full(366, np.nan)
        for i in range(366):
            v = f[idx == i]
            v = v[~np.isnan(v)]
            if len(v):
                m[i] = v.mean()
        if np.isnan(m).any():
            m = np.where(np.isnan(m), np.nanmean(m), m)
        out[name] = [round(float(x), 1) for x in _smooth_circ(m)]
    return out


def norm_step(log=print, max_pts=NORM_PER_RUN, pause=15):
    """Add up to max_pts missing points to data/maps/norm.json. Returns (done, total)."""
    f = _dir() / "norm.json"
    pts = norm_points()
    N = json.loads(f.read_text()) if f.exists() else {}
    if N.get("years") != list(NORM_YEARS):
        N = dict(years=list(NORM_YEARS), rows={})
    rows = N["rows"]
    # spread-out order (stride 7 is coprime with the point count) so a handful of points already cover the whole country
    n = len(pts)
    order = [pts[(i * 7) % n] for i in range(n)] if n % 7 else pts
    todo = [p for p in order if f"{p[0]},{p[1]}" not in rows][:max_pts]
    for p in todo:
        try:
            raw = _get(C.ARCH, dict(latitude=p[0], longitude=p[1], start_date=f"{NORM_YEARS[0]}-01-01", end_date=f"{NORM_YEARS[1]}-12-31",
                                    daily="temperature_2m_mean", temperature_unit="fahrenheit", timezone="UTC"), tries=4)
            raw = raw[0] if isinstance(raw, list) else raw
            rows[f"{p[0]},{p[1]}"] = _norm_from_series(raw["daily"]["time"], raw["daily"]["temperature_2m_mean"])
        except Exception as e:
            log("maps normals failed", p, str(e)[:60], flush=True)
            break
        time.sleep(pause)
    if todo:
        N["run"] = dt.datetime.now(dt.timezone.utc).isoformat()
        f.write_text(json.dumps(N))
    done = sum(1 for p in pts if f"{p[0]},{p[1]}" in rows)
    return done, len(pts)


def norm_value(N, var, d0, n_days, how):
    """Normal over n_days starting d0, at each stored point: (lat[], lon[], vals[]). how 'sum' or 'mean'."""
    la, lo, v = [], [], []
    idx = [doy_index(d0 + dt.timedelta(days=i)) for i in range(n_days)]
    for key, r in (N or {}).get("rows", {}).items():
        a, b = key.split(",")
        x = np.array(r[var])[idx]
        la.append(float(a)); lo.append(float(b))
        v.append(float(x.sum() if how == "sum" else x.mean()))
    return np.array(la), np.array(lo), np.array(v)


def norm_at(N, var, d0, n_days, how, qlat, qlon):
    la, lo, v = norm_value(N, var, d0, n_days, how)
    if len(v) < 8:
        return None
    return idw_pts(la, lo, v, qlat, qlon)


def _members(d, var):
    ks = [k for k in d if k == var or k.startswith(var + "_member")]
    return np.array([[np.nan if x is None else x for x in d[k]] for k in ks], float) if ks else None


def fetch_ens(T, log=print, pause=10):
    """ECMWF ENS at ~3 degree points: per point and week, the member values of HDD, CDD, coldest low and snowfall."""
    pts = norm_points()
    base = dict(daily="temperature_2m_mean,temperature_2m_min,snowfall_sum", temperature_unit="fahrenheit", precipitation_unit="inch", timezone=C.TZ, forecast_days=15, models=ENS_MODEL)
    out = {"pts": [], "wk": {"1": {"hdd": [], "cdd": [], "tmin": [], "snow": []}, "2": {"hdd": [], "cdd": [], "tmin": [], "snow": []}}}
    for ch in _chunks(pts, 8):
        try:
            raw = _get(C.ENS, dict(base, **C._loc(ch)))
        except C.QuotaError:
            raise
        except Exception as e:
            log("maps ens chunk failed", str(e)[:60], flush=True)
            continue
        raw = raw if isinstance(raw, list) else [raw]
        for p, it in zip(ch, raw):
            d = it["daily"]
            tm, tn, sn = _members(d, "temperature_2m_mean"), _members(d, "temperature_2m_min"), _members(d, "snowfall_sum")
            if tm is None:
                continue
            out["pts"].append(list(p))
            for w, (a, b) in (("1", (0, 7)), ("2", (7, 14))):
                seg = tm[:, a:b]
                ok = seg.shape[1] == 7
                def fix(x, nd):
                    return [None if np.isnan(v) else round(float(v), nd) for v in x]
                out["wk"][w]["hdd"].append(fix(np.clip(65 - seg, 0, None).sum(1), 0) if ok else [])
                out["wk"][w]["cdd"].append(fix(np.clip(seg - 65, 0, None).sum(1), 0) if ok else [])
                out["wk"][w]["tmin"].append(fix(tn[:, a:b].min(1), 0) if tn is not None and ok else [])
                out["wk"][w]["snow"].append(fix(np.nansum(sn[:, a:b], 1), 1) if sn is not None and ok else [])
        time.sleep(pause)
    if not ens_ok(out):
        raise RuntimeError(f"only {len(out['pts'])} of {len(pts)} ensemble points")
    out["T"] = T.isoformat()
    out["run"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return out


def fetch_z500(T, log=print, pause=10):
    """500 mb height (dam) at 12Z each day, ECMWF and GFS, on a 5 degree North America / Pacific / Atlantic lattice."""
    pts = [(float(a), float(b)) for a in Z_LATS for b in Z_LONS]
    out = {"pts": [list(p) for p in pts], "models": {}}
    for key, mid in MODELS.items():
        rows = []
        for ch in _chunks(pts, 25):
            raw = _get(C.FCST, dict(hourly="geopotential_height_500hPa", timezone="UTC", forecast_days=16, models=mid, **C._loc(ch)))
            raw = raw if isinstance(raw, list) else [raw]
            for it in raw:
                h = it["hourly"]
                v = h["geopotential_height_500hPa"]
                sel = [v[i] for i, t in enumerate(h["time"]) if t.endswith("T12:00")]
                out.setdefault("dates", [t[:10] for t in h["time"] if t.endswith("T12:00")])
                rows.append([None if x is None else round(x / 10.0, 1) for x in sel])
            time.sleep(pause)
        out["models"][key] = rows
    out["T"] = T.isoformat()
    out["run"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return out


def z_lattice():
    lons = np.arange(Z_LONS[0], Z_LONS[-1] + 0.1, 1.0)
    lats = np.arange(Z_LATS[0], Z_LATS[-1] + 0.1, 1.0)
    return lons, lats
