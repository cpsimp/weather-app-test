"""Shared data layer: Open-Meteo models, normals, NWS events, CPC indices, snapshots."""
from __future__ import annotations
import datetime as dt, io, json, os, re, time, warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA = Path(__file__).resolve().parent.parent / "data"
TZ = "America/New_York"
SEAS = "https://seasonal-api.open-meteo.com/v1/seasonal"
ENS = "https://ensemble-api.open-meteo.com/v1/ensemble"
ARCH = "https://archive-api.open-meteo.com/v1/archive"
FCST = "https://api.open-meteo.com/v1/forecast"
NWS = "https://api.weather.gov/alerts/active"
CPC = "https://ftp.cpc.ncep.noaa.gov/cwlinks/"
UA = {"User-Agent": "degree-day-desk (github)", "Accept": "application/geo+json"}
ALERT_THR = float(os.environ.get("ALERT_THR", 10))  # Wk1-2 degree-day shift vs prior run

CITIES = {
    "Philadelphia": (39.95, -75.16), "Columbus": (39.96, -83.00), "Chicago": (41.88, -87.63), "Newark": (40.73, -74.17), "Washington DC": (38.90, -77.04),
    "Richmond": (37.54, -77.44), "Ashburn": (39.04, -77.49), "Norfolk": (36.85, -76.29), "New York": (40.71, -74.01), "Albany": (42.65, -73.76),
    "Dallas": (32.78, -96.80), "Houston": (29.76, -95.37), "Atlanta": (33.75, -84.39), "Baltimore": (39.29, -76.61), "Pittsburgh": (40.44, -80.00),
    "Cincinnati": (39.10, -84.51), "Cleveland": (41.50, -81.69), "Buffalo": (42.89, -78.88), "Rochester": (43.16, -77.61), "Syracuse": (43.05, -76.15),
    "San Antonio": (29.42, -98.49), "Austin": (30.27, -97.74), "Los Angeles": (34.05, -118.24), "Miami": (25.76, -80.19), "Phoenix": (33.45, -112.07),
    "Boston": (42.36, -71.06), "Detroit": (42.33, -83.05), "Minneapolis": (44.98, -93.27), "Seattle": (47.61, -122.33),
}
MODES = {"load": "Load-weighted", "pop": "Population-weighted"}
# load = shares of winter (Dec-Feb 2023-26) zonal load from Grid Status, mapped to the nearest tracked city (PJM, NYISO, ERCOT; the Dominion split is an estimate);
# ConUS Gas = 2024 EIA residential + commercial gas deliveries by state (Natural Gas Annual table 15), mapped to nearest cities (Rockies use a Minneapolis/Seattle blend).
# (previously: hand-picked load shares.) pop = approximate metro populations in millions (2020-ish); normalised on use.
REG = {
    "PJM RTO": dict(load={"Columbus": 0.171, "Philadelphia": 0.155, "Chicago": 0.109, "Pittsburgh": 0.102, "Cleveland": 0.08, "Newark": 0.077, "Ashburn": 0.072, "Cincinnati": 0.072, "Richmond": 0.048, "Norfolk": 0.04, "Baltimore": 0.038, "Washington DC": 0.035},
                    pop={"Chicago": 9.6, "Washington DC": 6.4, "Philadelphia": 6.2, "Newark": 3.5, "Baltimore": 2.8, "Pittsburgh": 2.4, "Cincinnati": 2.3,
                         "Columbus": 2.1, "Cleveland": 2.1, "Norfolk": 1.8, "Richmond": 1.3}, states="PA,NJ,MD,DE,DC,VA,WV,OH,IL,IN,KY,MI"),
    "PJM East": dict(load={"Philadelphia": 0.474, "Newark": 0.235, "Baltimore": 0.117, "Washington DC": 0.108, "Pittsburgh": 0.066},
                     pop={"Washington DC": 6.4, "Philadelphia": 6.2, "Newark": 3.5, "Baltimore": 2.8, "Pittsburgh": 2.4}, states="PA,NJ,MD,DE,DC"),
    "PJM West": dict(load={"Columbus": 0.333, "Chicago": 0.213, "Cleveland": 0.157, "Pittsburgh": 0.156, "Cincinnati": 0.141},
                     pop={"Chicago": 9.6, "Pittsburgh": 2.4, "Cincinnati": 2.3, "Columbus": 2.1, "Cleveland": 2.1}, states="OH,IL,IN,KY,MI,WV"),
    "PJM DOM": dict(load={"Ashburn": .45, "Richmond": .30, "Norfolk": .25}, pop={"Ashburn": 3.0, "Norfolk": 1.8, "Richmond": 1.3}, states="VA,NC"),
    "NYISO": dict(load={"New York": 0.559, "Syracuse": 0.144, "Albany": 0.135, "Buffalo": 0.099, "Rochester": 0.064}, pop={"New York": 11.0, "Buffalo": 1.2, "Albany": 1.1, "Rochester": 1.1, "Syracuse": .66}, states="NY"),
    "ERCOT": dict(load={"Dallas": 0.524, "Houston": 0.243, "San Antonio": 0.154, "Austin": 0.079}, pop={"Dallas": 7.6, "Houston": 7.1, "San Antonio": 2.6, "Austin": 2.3}, states="TX"),
    "ConUS Gas": dict(load={"Chicago": 0.124, "Los Angeles": 0.097, "Minneapolis": 0.089, "New York": 0.067, "Dallas": 0.062, "Atlanta": 0.061, "Seattle": 0.057, "Detroit": 0.056, "Newark": 0.047, "Boston": 0.037, "Richmond": 0.037, "Cincinnati": 0.032, "Columbus": 0.03, "Pittsburgh": 0.03, "Philadelphia": 0.027, "Houston": 0.026, "Phoenix": 0.023, "Cleveland": 0.019, "Baltimore": 0.019, "Albany": 0.018, "Buffalo": 0.018, "Miami": 0.011, "San Antonio": 0.005, "Austin": 0.005, "Washington DC": 0.003},
                      pop={"New York": 20.1, "Los Angeles": 13.2, "Chicago": 9.6, "Dallas": 7.6, "Houston": 7.1, "Washington DC": 6.4, "Philadelphia": 6.2,
                           "Atlanta": 6.1, "Miami": 6.1, "Phoenix": 5.0, "Boston": 4.9, "Detroit": 4.4, "Seattle": 4.0, "Minneapolis": 3.7}, states="NY,IL,TX,GA,PA,OH"),
}


def cities(reg):
    """Every city used by either weighting, in a fixed order (the order locations are requested in)."""
    return list(dict.fromkeys([*REG[reg]["load"], *REG[reg]["pop"]]))


def pts(reg):
    return [(*CITIES[c], c) for c in cities(reg)]


def wvec(reg, mode="load"):
    w = np.array([REG[reg][mode].get(c, 0.0) for c in cities(reg)], float)
    return w / w.sum()


def slug(city):
    return city.lower().replace(" ", "_")


# key: (label, days, kind, open-meteo model id)
MODELS = {
    "ecens": ("EC ENS", 15, "ens", "ecmwf_ifs025"), "aifs": ("EC AIFS", 15, "ens", "ecmwf_aifs025"),
    "ec46": ("EC 46d", 46, "seas", ""), "gefs": ("GEFS", 35, "ens", "gfs05"),
    "geps": ("GEPS", 32, "ens", "gem_global"), "icon": ("ICON", 7, "ens", "icon_seamless"),
    "ukmo": ("UKMO", 7, "ens", "ukmo_global_ensemble_20km"),
}
WT = {  # blend weights by lead week, renormalized over models that cover the week
    1: dict(ecens=.25, aifs=.20, gefs=.25, geps=.10, icon=.10, ukmo=.05, ec46=.05),
    2: dict(ecens=.30, aifs=.20, gefs=.30, geps=.10, ec46=.10),
    3: dict(ec46=.40, gefs=.40, geps=.20), 4: dict(ec46=.50, gefs=.35, geps=.15),
    5: dict(ec46=.70, gefs=.30), 6: dict(ec46=1.0),
}
F = ("hdd", "cdd", "h10", "h90", "c10", "c90", "cold", "hot")


def today_est() -> dt.date:
    return dt.datetime.now(ZoneInfo(TZ)).date()


class QuotaError(RuntimeError):
    """Open-Meteo's hourly/daily quota is used up, or the job ran out of time: retrying now is pointless."""


JOB = {"deadline": None}  # set by snapshot.py: wait out per-minute limits and slow answers instead of giving up quickly as a page must


def _retry_wait(err, i):
    if JOB["deadline"] is None:
        return 1.5 * (i + 1) ** 2
    return 62 if "minutely" in str(err).lower() else 10 * (i + 1)


def get(url, params, tries=3):
    err = None
    for i in range(tries):
        if JOB["deadline"] is not None and time.time() > JOB["deadline"]:
            raise QuotaError("job time budget used up")
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30 if JOB["deadline"] is None else 60)
            j = r.json()
            f = j[0] if isinstance(j, list) and j else j
            if isinstance(f, dict) and f.get("error"):
                raise RuntimeError(f.get("reason", "API error"))
            r.raise_for_status()
            return j
        except Exception as e:
            err = e
            if re.search(r"(daily|hourly) api request limit", str(e), re.I):
                raise QuotaError(str(e)) from e
            if i < tries - 1:
                if JOB["deadline"] is not None:
                    print("retry", url.split("/")[2], str(e)[:80], flush=True)
                time.sleep(_retry_wait(e, i))
    raise err


def _loc(pts):
    return dict(latitude=",".join(str(p[0]) for p in pts), longitude=",".join(str(p[1]) for p in pts))


def actual_dd(reg, start_iso, mode="load", T=None):
    """Observed weighted HDD/CDD per day from start_iso up to yesterday (archive has ~5 day lag, so the last week comes from the forecast API's past days)."""
    T = T or today_est()
    P, w = pts(reg), wvec(reg, mode)
    base = dict(daily="temperature_2m_mean", temperature_unit="fahrenheit", timezone=TZ)

    def dser(arr):
        X = np.array([[np.nan if v is None else v for v in it["daily"]["temperature_2m_mean"]] for it in arr], float)[:, None, :]
        _, h, c = weigh(X, w)
        return pd.DataFrame({"hdd": h[0], "cdd": c[0]}, index=arr[0]["daily"]["time"])
    parts = []
    arch_end = T - dt.timedelta(days=6)
    if dt.date.fromisoformat(start_iso) <= arch_end:
        parts.append(dser(get_multi(ARCH, dict(base, start_date=start_iso, end_date=arch_end.isoformat()), P)))
    parts.append(dser(get_multi(FCST, dict(base, past_days=7, forecast_days=1), P)))
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[(s.index < T.isoformat()) & (s.index >= start_iso)]


def get_multi(url, params, plist, n=4):
    """Same as get() but splits many locations into small requests (big multi-city calls time out). Returns one dict per location, in order."""
    out = []
    for i in range(0, len(plist), n):
        raw = get(url, dict(params, **_loc(plist[i:i + n])))
        out += raw if isinstance(raw, list) else [raw]
    return out


def members(raw):
    """Per-city member temperatures: (times, array[city, member, day]) in F. Seasonal data uses (tmax+tmin)/2."""
    arr = raw if isinstance(raw, list) else [raw]
    d0 = arr[0].get("daily", {})
    times = d0.get("time", [])
    keys = [k for k, v in d0.items() if k != "time" and isinstance(v, list)]
    defs = [(k, None) for k in keys if k.startswith("temperature_2m_mean")] or \
           [(k, "temperature_2m_min" + k[18:]) for k in keys if k.startswith("temperature_2m_max")]
    arrf = lambda k: np.array([[np.nan if v is None else v for v in it["daily"][k]] for it in arr], float)
    out = []
    for a, b in defs:
        A = arrf(a)
        out.append(A if b is None else (A + arrf(b)) / 2)
    return times, np.array(out).transpose(1, 0, 2)


def weigh(T, w):
    """Weight DEGREE-DAYS (not temperature) across cities. T[city, member, day] -> (temp, hdd, cdd), each [member, day]."""
    w = np.asarray(w, float)[:, None, None]
    ok = ~np.isnan(T)
    den = np.where(ok, w, 0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = lambda X: (np.where(ok, X, 0) * w).sum(0) / den
        return f(T), f(np.clip(65 - T, 0, None)), f(np.clip(T - 65, 0, None))


def stats(times, Tw, H, Cd, maxd):
    n = min(len(times), maxd)
    m, H, Cd = Tw[:, :n], H[:, :n], Cd[:, :n]
    ok = np.where(~np.isnan(m).all(0))[0]  # drop trailing days with no data (e.g. GEFS day 35)
    n = int(ok.max()) + 1 if len(ok) else 0
    m, H, Cd = m[:, :n], H[:, :n], Cd[:, :n]
    daily = pd.DataFrame({"hdd": np.nanmean(H, 0), "cdd": np.nanmean(Cd, 0)}, index=list(times[:n]))
    weeks = {}
    for w in range(1, 7):
        a, b = (w - 1) * 7, w * 7
        if b > n:
            continue
        keep = ~np.isnan(m[:, a:b]).any(1)
        if not keep.any():
            continue
        mm, Hs, Cs = m[keep, a:b], H[keep, a:b].sum(1), Cd[keep, a:b].sum(1)
        weeks[w] = dict(dates=list(daily.index[a:b]), hdd=Hs.mean(), cdd=Cs.mean(), h10=np.percentile(Hs, 10), h90=np.percentile(Hs, 90),
                        c10=np.percentile(Cs, 10), c90=np.percentile(Cs, 90), cold=(mm.min(1) <= 32).mean() * 100, hot=(mm.max(1) >= 82).mean() * 100)
    return daily, weeks


def fetch_raw_members(reg, mk, start: dt.date):
    return fetch_members_at(pts(reg), mk, start)


def fetch_members_at(P, mk, start: dt.date):
    """(times, array[point, member, day]) for any list of (lat, lon, name) points."""
    _, days, kind, mid = MODELS[mk]
    base = dict(temperature_unit="fahrenheit", timezone=TZ)
    end = (start + dt.timedelta(days=days - 1)).isoformat()
    if kind == "seas":
        q = dict(base, daily="temperature_2m_max,temperature_2m_min")
        try:
            raw = get_multi(SEAS, dict(q, start_date=start.isoformat(), end_date=end), P)
        except Exception:
            raw = get_multi(SEAS, dict(q, forecast_days=days), P)
    else:
        raw = get_multi(ENS, dict(base, daily="temperature_2m_mean", start_date=start.isoformat(), end_date=end, models=mid), P)
    times, T = members(raw)
    if not len(times) or not T.size:
        raise RuntimeError("no data returned")
    return times, T


def fetch_city_members(mk, start: dt.date, n=4, passes=2, log=print):
    """One download per city for a model, shared by every region: (times, {city: array[member, day]}, last error or None).
    Groups of cities that fail are tried again at the end; cities that still fail are simply absent."""
    todo = [list(CITIES)[i:i + n] for i in range(0, len(CITIES), n)]
    times, got, err = None, {}, None
    for _ in range(passes):
        failed = []
        for group in todo:
            try:
                t, A = fetch_members_at([(*CITIES[c], c) for c in group], mk, start)
                if times is None:
                    times, shape = list(t), A.shape[1:]
                if list(t) != times or A.shape[1:] != shape:
                    raise RuntimeError("cities returned different dates or members")
                got.update(zip(group, A))
            except QuotaError as e:
                return times, got, e
            except Exception as e:
                err = e
                failed.append(group)
                log("retry later", mk, group, str(e)[:80], flush=True)
        todo = failed
        if not todo:
            return times, got, None
    return times, got, err


def fetch_model_modes(reg, mk, start: dt.date):
    """{mode: (daily, weeks)} for both weightings from ONE download."""
    times, T = fetch_raw_members(reg, mk, start)
    out = {}
    for mode in MODES:
        Tw, H, Cd = weigh(T, wvec(reg, mode))
        daily, weeks = stats(times, Tw, H, Cd, MODELS[mk][1])
        if daily.empty:
            raise RuntimeError("empty series")
        out[mode] = (daily, weeks)
    return out


def fetch_model(reg, mk, start: dt.date, mode="load"):
    return fetch_model_modes(reg, mk, start)[mode]


def blend_weeks(models):
    out = {}
    for w in range(1, 7):
        parts = [(WT[w].get(mk, 0), wk[w]) for mk, (_, wk) in models.items() if w in wk and WT[w].get(mk, 0)]
        if parts:
            sw = sum(k for k, _ in parts)
            out[w] = {f: sum(k * x[f] for k, x in parts) / sw for f in F}
            out[w]["dates"] = parts[0][1]["dates"]
    return out


def blend_daily(models, start):
    dates = sorted(set().union(*[set(d.index) for d, _ in models.values()])) if models else []
    rows = {}
    for ds in dates:
        w = min(6, max(1, (pd.Timestamp(ds) - pd.Timestamp(start)).days // 7 + 1))
        h = c = sw = 0.0
        for mk, (d, _) in models.items():
            k = WT[w].get(mk, 0)
            if k and ds in d.index:
                h += k * d.at[ds, "hdd"]; c += k * d.at[ds, "cdd"]; sw += k
        if sw:
            rows[ds] = (h / sw, c / sw)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["hdd", "cdd"])


def like_for_like(cur, prev, start):
    """Blend two sets of runs over ONLY the models and dates both have: (current blend, prior blend).
    Otherwise a model that is missing from one side, or covers one day less, shows up as a forecast change."""
    a, b = {}, {}
    for mk in cur:
        if mk in prev:
            ix = cur[mk].index.intersection(prev[mk].index)
            if len(ix):
                a[mk], b[mk] = (cur[mk].loc[ix], {}), (prev[mk].loc[ix], {})
    return blend_daily(a, start), blend_daily(b, start)


def rev(cur, prev, dates, col):
    """Average daily change vs prior run, scaled to the whole week."""
    d = [cur.at[x, col] - prev.at[x, col] for x in dates if x in cur.index and x in prev.index]
    return float(np.mean(d) * len(dates)) if d else None


def vs_norm(v, nm, dates, col, which):
    if not nm:
        return None
    i = {"hdd": 0, "cdd": 1}[col] + (0 if which == "30" else 2)
    vals = [nm[d[5:]][i] for d in dates if d[5:] in nm]
    return float(v - np.mean(vals) * len(dates)) if vals else None


def fetch_city_norm(city, fetch=False):
    """Daily HDD/CDD normals for one city: {MM-DD: [h30, c30, h10, c10]} (30Y = 1991-2020, 10Y = last 10 full years)."""
    f = DATA / "normals" / "city" / (slug(city) + ".json")
    if f.exists():
        return json.loads(f.read_text())
    if not fetch:
        return None
    Y = today_est().year
    lat, lon = CITIES[city]
    raw = get(ARCH, dict(latitude=lat, longitude=lon, start_date="1991-01-01", end_date=f"{Y-1}-12-31", daily="temperature_2m_mean", temperature_unit="fahrenheit", timezone=TZ))
    raw = raw[0] if isinstance(raw, list) else raw
    t = np.array([np.nan if v is None else v for v in raw["daily"]["temperature_2m_mean"]], float)
    times = raw["daily"]["time"]
    df = pd.DataFrame({"md": [x[5:] for x in times], "y": [int(x[:4]) for x in times], "h": np.clip(65 - t, 0, None), "c": np.clip(t - 65, 0, None)}).dropna()
    a = df[df.y <= 2020].groupby("md")[["h", "c"]].mean()
    b = df[df.y >= Y - 10].groupby("md")[["h", "c"]].mean()
    out = {md: [round(a.at[md, "h"], 2), round(a.at[md, "c"], 2), round(b.at[md, "h"], 2), round(b.at[md, "c"], 2)] for md in a.index if md in b.index}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def missing_city_norms():
    return [c for c in CITIES if not (DATA / "normals" / "city" / (slug(c) + ".json")).exists()]


def fetch_norm(reg, fetch=False, mode="load"):
    """Region normals = weighted sum of the saved per-city normals (degree-days are additive, so this is exact).
    Falls back to the old single-file normals for load weighting until the city files exist."""
    w = {c: REG[reg][mode][c] for c in REG[reg][mode]}
    tot = sum(w.values())
    parts = {c: fetch_city_norm(c, fetch) for c in w}
    if all(parts.values()):
        days = set.intersection(*[set(p) for p in parts.values()])
        return {md: [round(sum(w[c] / tot * parts[c][md][i] for c in w), 2) for i in range(4)] for md in sorted(days)}
    f = DATA / "normals" / (reg.replace(" ", "_") + ".json")
    if mode == "load" and f.exists():
        return json.loads(f.read_text())
    return None


def fetch_event_daily(P):
    """16-day snow / rain / temperature / gust forecast, one dict per point."""
    return get_multi(FCST, dict(daily="snowfall_sum,precipitation_sum,temperature_2m_max,temperature_2m_min,wind_gusts_10m_max", temperature_unit="fahrenheit",
                         precipitation_unit="inch", wind_speed_unit="mph", timezone=TZ, forecast_days=16), P, n=5)


def fetch_events(reg, arr=None):
    arr = arr or fetch_event_daily(pts(reg))
    col = lambda k: np.array([[np.nan if v is None else v for v in it["daily"][k]] for it in arr], float)
    fx = pd.DataFrame({"date": arr[0]["daily"]["time"], "snow": col("snowfall_sum").max(0), "rain": col("precipitation_sum").max(0),
                       "hi": col("temperature_2m_max").max(0), "lo": col("temperature_2m_min").min(0), "gust": col("wind_gusts_10m_max").max(0)})
    al = []
    try:
        j = requests.get(NWS, params={"area": REG[reg]["states"]}, headers=UA, timeout=30).json()
        keep = ("Winter Storm", "Blizzard", "Ice Storm", "Extreme Cold", "Wind Chill", "Excessive Heat", "Heat Advisory", "High Wind", "Hurricane", "Tropical Storm", "Flood", "Tornado", "Severe Thunderstorm")
        rank = {"Extreme": 3, "Severe": 2, "Moderate": 1, "Minor": 0}
        grp = {}
        for f in j.get("features", []):
            p = f.get("properties", {})
            ev = p.get("event", "")
            if ev.startswith(keep) or any(k in ev for k in keep):
                x = grp.setdefault(ev, dict(Event=ev, Count=0, Severity=p.get("severity", "")))
                x["Count"] += 1
                if rank.get(p.get("severity"), 0) > rank.get(x["Severity"], 0):
                    x["Severity"] = p.get("severity")
        al = sorted(grp.values(), key=lambda x: -rank.get(x["Severity"], 0))
    except Exception:
        pass
    return fx, al


def flag_days(fx):
    rows = []
    for r in fx.itertuples():
        t = []
        if r.snow >= 8: t.append(f"MAJOR SNOW {r.snow:.0f} in")
        elif r.snow >= 3: t.append(f"snow {r.snow:.1f} in")
        if r.lo <= 5: t.append(f"EXTREME COLD {r.lo:.0f}F")
        elif r.lo <= 15: t.append(f"cold {r.lo:.0f}F")
        if r.hi >= 100: t.append(f"EXTREME HEAT {r.hi:.0f}F")
        elif r.hi >= 95: t.append(f"heat {r.hi:.0f}F")
        if r.gust >= 45: t.append(f"gusts {r.gust:.0f} mph")
        if r.rain >= 2: t.append(f"rain {r.rain:.1f} in")
        if t:
            rows.append({"Date": r.date[5:], "Risk": ", ".join(t)})
    return pd.DataFrame(rows, columns=["Date", "Risk"])


IDX = {"PNA": "norm.daily.pna.gfs.z500.120days.csv", "NAO": "norm.daily.nao.gfs.z500.120days.csv", "AO": "norm.daily.ao.gfs.z1000.120days.csv"}


def fetch_index(name):
    """CPC file rows are lead, init time, index, valid time. Obs = lead 0; forecast = latest init."""
    r = requests.get(CPC + IDX[name], timeout=45)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text)).iloc[:, :4]
    df.columns = ["lead", "init", "v", "valid"]
    df["valid"] = df["valid"].astype(str).str[:10]
    df["lead"] = pd.to_numeric(df["lead"], errors="coerce")
    obs = df[df.lead == 0].set_index("valid")["v"]
    fc = df[df.init == df["init"].max()].set_index("valid")["v"]
    s = pd.concat([obs, fc])
    s = s[~s.index.duplicated(keep="last")].sort_index()
    t = today_est()
    return s[(s.index >= (t - dt.timedelta(days=25)).isoformat()) & (s.index <= (t + dt.timedelta(days=16)).isoformat())]


# ---- snapshots (written by the GitHub Action, read by the app)
# v2 snapshots (both weightings, degree-day weighted) live in data/snap2. Old ones (data/snapshots) are only used until the first v2 exists,
# so history is never mixed across the two methods.
def _dir():
    d2 = DATA / "snap2"
    return d2 if d2.exists() and any(d2.glob("*.json")) else DATA / "snapshots"


def list_snaps():
    return sorted(p.stem for p in _dir().glob("*.json"))


def load_snap(name):
    return json.loads((_dir() / f"{name}.json").read_text())


def snap_raw(snap, reg, mode="load"):
    """{model: {date: [hdd, cdd]}} for one region and weighting. Legacy snapshots only have the old single weighting (treated as 'load')."""
    d = snap["data"]
    if snap.get("ver") == 2:
        d = d.get(mode, {})
    elif mode != "load":
        return {}
    return d.get(reg, {})


def snap_models(snap, reg, mode="load"):
    return {mk: (pd.DataFrame.from_dict(m, orient="index", columns=["hdd", "cdd"]).dropna(), {}) for mk, m in snap_raw(snap, reg, mode).items() if m}


def rev_alerts(cur, prev, thr=ALERT_THR, mode="load"):
    out = []
    for reg in REG:
        c, p = like_for_like({k: v[0] for k, v in snap_models(cur, reg, mode).items()}, {k: v[0] for k, v in snap_models(prev, reg, mode).items()}, cur["start"])
        if c.empty or p.empty:
            continue
        dates = [d for d in c.index if d >= cur["start"]][:14]
        for col in ("hdd", "cdd"):
            v = rev(c, p, dates, col)
            if v is not None and abs(v) >= thr:
                out.append(dict(region=reg, metric=col.upper(), rev=round(v, 1)))
    return out
