"""Shared data layer: Open-Meteo models, normals, NWS events, CPC indices, snapshots."""
from __future__ import annotations
import datetime as dt, io, json, os, time, warnings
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

REG = {
    "PJM RTO": dict(pts=[(39.95, -75.16, .35), (39.96, -83.00, .30), (41.88, -87.63, .35)], states="PA,NJ,MD,DE,DC,VA,WV,OH,IL,IN,KY,MI"),
    "PJM East": dict(pts=[(39.95, -75.16, .40), (40.73, -74.17, .35), (38.90, -77.04, .25)], states="PA,NJ,MD,DE,DC"),
    "PJM West": dict(pts=[(39.96, -83.00, .45), (41.88, -87.63, .55)], states="OH,IL,IN,KY,MI,WV"),
    "PJM DOM": dict(pts=[(37.54, -77.44, .45), (39.04, -77.49, .35), (36.85, -76.29, .20)], states="VA,NC"),
    "NYISO": dict(pts=[(40.71, -74.01, .72), (42.65, -73.76, .28)], states="NY"),
    "ERCOT": dict(pts=[(32.78, -96.80, .52), (29.76, -95.37, .48)], states="TX"),
    "ConUS Gas": dict(pts=[(40.71, -74.01, .30), (41.88, -87.63, .30), (29.76, -95.37, .22), (33.75, -84.39, .18)], states="NY,IL,TX,GA,PA,OH"),
}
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


def get(url, params, tries=3):
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            j = r.json()
            f = j[0] if isinstance(j, list) and j else j
            if isinstance(f, dict) and f.get("error"):
                raise RuntimeError(f.get("reason", "API error"))
            r.raise_for_status()
            return j
        except Exception as e:
            err = e
            time.sleep(1.5 * (i + 1) ** 2)
    raise err


def _loc(pts):
    return dict(latitude=",".join(str(p[0]) for p in pts), longitude=",".join(str(p[1]) for p in pts))


def members(raw, wts):
    arr = raw if isinstance(raw, list) else [raw]
    d0 = arr[0].get("daily", {})
    times = d0.get("time", [])
    keys = [k for k, v in d0.items() if k != "time" and isinstance(v, list)]
    defs = [(k, None) for k in keys if k.startswith("temperature_2m_mean")] or \
           [(k, "temperature_2m_min" + k[18:]) for k in keys if k.startswith("temperature_2m_max")]
    w = np.array(wts, float)[:, None]
    arrf = lambda k: np.array([[np.nan if v is None else v for v in it["daily"][k]] for it in arr], float)
    out = []
    for a, b in defs:
        A = arrf(a)
        T = A if b is None else (A + arrf(b)) / 2
        ok = ~np.isnan(T)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((np.where(ok, T, 0) * w).sum(0) / np.where(ok, w, 0).sum(0))
    return times, np.array(out)


def stats(times, mem, maxd):
    n = min(len(times), maxd)
    m = mem[:, :n]
    ok = np.where(~np.isnan(m).all(0))[0]  # drop trailing days with no data (e.g. GEFS day 35)
    n = int(ok.max()) + 1 if len(ok) else 0
    m = m[:, :n]
    h, c = np.clip(65 - m, 0, None), np.clip(m - 65, 0, None)
    daily = pd.DataFrame({"hdd": np.nanmean(h, 0), "cdd": np.nanmean(c, 0)}, index=list(times[:n]))
    weeks = {}
    for w in range(1, 7):
        a, b = (w - 1) * 7, w * 7
        if b > n:
            continue
        mm = m[:, a:b]
        mm = mm[~np.isnan(mm).any(1)]
        if not len(mm):
            continue
        H, Cc = np.clip(65 - mm, 0, None).sum(1), np.clip(mm - 65, 0, None).sum(1)
        weeks[w] = dict(dates=list(daily.index[a:b]), hdd=H.mean(), cdd=Cc.mean(), h10=np.percentile(H, 10), h90=np.percentile(H, 90),
                        c10=np.percentile(Cc, 10), c90=np.percentile(Cc, 90), cold=(mm.min(1) <= 32).mean() * 100, hot=(mm.max(1) >= 82).mean() * 100)
    return daily, weeks


def fetch_model(reg, mk, start: dt.date):
    _, days, kind, mid = MODELS[mk]
    pts = REG[reg]["pts"]
    base = dict(_loc(pts), temperature_unit="fahrenheit", timezone=TZ)
    end = (start + dt.timedelta(days=days - 1)).isoformat()
    if kind == "seas":
        q = dict(base, daily="temperature_2m_max,temperature_2m_min")
        try:
            raw = get(SEAS, dict(q, start_date=start.isoformat(), end_date=end))
        except Exception:
            raw = get(SEAS, dict(q, forecast_days=days))
    else:
        raw = get(ENS, dict(base, daily="temperature_2m_mean", start_date=start.isoformat(), end_date=end, models=mid))
    times, mem = members(raw, [p[2] for p in pts])
    if not len(times) or not len(mem):
        raise RuntimeError("no data returned")
    daily, weeks = stats(times, mem, days)
    if daily.empty:
        raise RuntimeError("empty series")
    return daily, weeks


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


def fetch_norm(reg, fetch=False):
    """Daily HDD/CDD normals: {MM-DD: [h30, c30, h10, c10]} (30Y = 1991-2020, 10Y = last 10 full years)."""
    f = DATA / "normals" / (reg.replace(" ", "_") + ".json")
    if f.exists():
        return json.loads(f.read_text())
    if not fetch:  # the web app only reads saved normals; the snapshot job downloads them
        return None
    Y = today_est().year
    pts = REG[reg]["pts"]
    raw = get(ARCH, dict(_loc(pts), start_date="1991-01-01", end_date=f"{Y-1}-12-31", daily="temperature_2m_mean", temperature_unit="fahrenheit", timezone=TZ))
    arr = raw if isinstance(raw, list) else [raw]
    times = arr[0]["daily"]["time"]
    T = np.array([[np.nan if v is None else v for v in it["daily"]["temperature_2m_mean"]] for it in arr], float)
    w = np.array([p[2] for p in pts])[:, None]
    ok = ~np.isnan(T)
    t = (np.where(ok, T, 0) * w).sum(0) / np.where(ok, w, 0).sum(0)
    df = pd.DataFrame({"md": [x[5:] for x in times], "y": [int(x[:4]) for x in times], "h": np.clip(65 - t, 0, None), "c": np.clip(t - 65, 0, None)}).dropna()
    a = df[df.y <= 2020].groupby("md")[["h", "c"]].mean()
    b = df[df.y >= Y - 10].groupby("md")[["h", "c"]].mean()
    out = {md: [round(a.at[md, "h"], 2), round(a.at[md, "c"], 2), round(b.at[md, "h"], 2), round(b.at[md, "c"], 2)] for md in a.index if md in b.index}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def fetch_events(reg):
    pts = REG[reg]["pts"]
    raw = get(FCST, dict(_loc(pts), daily="snowfall_sum,precipitation_sum,temperature_2m_max,temperature_2m_min,wind_gusts_10m_max", temperature_unit="fahrenheit",
                         precipitation_unit="inch", wind_speed_unit="mph", timezone=TZ, forecast_days=16))
    arr = raw if isinstance(raw, list) else [raw]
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


def fetch_oni():
    txt = requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", timeout=30).text.strip().split("\n")[-1].split()
    return f"{txt[0]} {txt[1]}", float(txt[-1])


# ---- snapshots (written by the GitHub Action, read by the app)
def list_snaps():
    return sorted(p.stem for p in (DATA / "snapshots").glob("*.json"))


def load_snap(name):
    return json.loads((DATA / "snapshots" / f"{name}.json").read_text())


def snap_models(snap, reg):
    return {mk: (pd.DataFrame.from_dict(m, orient="index", columns=["hdd", "cdd"]).dropna(), {}) for mk, m in snap["data"].get(reg, {}).items() if m}


def rev_alerts(cur, prev, thr=ALERT_THR):
    out = []
    for reg in cur["data"]:
        c = blend_daily(snap_models(cur, reg), cur["start"])
        p = blend_daily(snap_models(prev, reg), prev["start"])
        if c.empty or p.empty:
            continue
        dates = list(c.index[:14])
        for col in ("hdd", "cdd"):
            v = rev(c, p, dates, col)
            if v is not None and abs(v) >= thr:
                out.append(dict(region=reg, metric=col.upper(), rev=round(v, 1)))
    return out
