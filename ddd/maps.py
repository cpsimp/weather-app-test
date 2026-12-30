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
MAPS_RUN_HOURS = (8, 20)  # UTC hours of the snapshot runs that rebuild the maps (after the 00z / 12z model suites)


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
        except Exception as e:
            err = e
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
    for ch in _chunks(pts, 6):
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
    if len(got_pts) < max(10, len(pts) // 2):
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


def due(now):
    """Rebuild only on the 08Z and 20Z runs, or when no file exists yet (manual runs)."""
    f = C.DATA / "maps" / "grid.json"
    return (not f.exists()) or now.hour in MAPS_RUN_HOURS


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
    if not out["models"]:
        raise RuntimeError("no model data for the maps")
    coarse = [p for p in pts if round((p[0] - 24.5) / STEP) % 2 == 0 and round((p[1] + 124.5) / STEP) % 2 == 0]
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
