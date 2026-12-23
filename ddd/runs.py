"""Model-run bookkeeping: which cycle (init time) each stored forecast came from, and run-vs-run matching."""
from __future__ import annotations
import datetime as dt, hashlib
import pandas as pd, requests
from . import core as C

META = "https://api.open-meteo.com/data/{}/static/meta.json"
META_ID = {"ecens": "ecmwf_ifs025", "aifs": "ecmwf_aifs025_ensemble", "gefs": "ncep_gefs05", "geps": "cmc_gem_geps",
           "icon": "dwd_icon_eps", "ukmo": "ukmo_global_ensemble_20km", "ec46": "ecmwf_seasonal"}  # best effort; falls back to inference
CYCLES = {"ecens": (0, 12), "aifs": (0, 6, 12, 18), "gefs": (0, 6, 12, 18), "geps": (0, 12), "icon": (0, 12), "ukmo": (0, 12), "ec46": (0,)}
LAG = {"ecens": 8, "aifs": 6, "gefs": 5, "geps": 6, "icon": 5, "ukmo": 6, "ec46": 9}  # hours from init until Open-Meteo has it


def meta_init(mk):
    try:
        r = requests.get(META.format(META_ID[mk]), timeout=20)
        r.raise_for_status()
        return dt.datetime.fromtimestamp(r.json()["last_run_initialisation_time"], dt.timezone.utc)
    except Exception:
        return None


def infer_init(mk, when):
    t = when - dt.timedelta(hours=LAG[mk])
    for back in range(49):
        c = (t - dt.timedelta(hours=back)).replace(minute=0, second=0, microsecond=0)
        if c.hour in CYCLES[mk]:
            return c


def label_init(mk, now):
    """(init datetime, source). Uses Open-Meteo metadata when it looks sane, else a schedule-based inference."""
    m = meta_init(mk)
    if m and now - dt.timedelta(hours=60) <= m <= now and m.hour in CYCLES[mk]:
        return m, "meta"
    return infer_init(mk, now), "inferred"


def run_store(reg, limit=80):
    """{model: {init_datetime: (daily DataFrame, source)}}; unchanged forecasts are not counted as new runs."""
    out, last = {mk: {} for mk in C.MODELS}, {}
    for name in C.list_snaps()[-limit:]:
        sn = C.load_snap(name)
        when = dt.datetime.strptime(name, "%Y-%m-%d_%H%M").replace(tzinfo=dt.timezone.utc)
        for mk, m in sn["data"].get(reg, {}).items():
            df = pd.DataFrame.from_dict(m, orient="index", columns=["hdd", "cdd"]).dropna() if m else pd.DataFrame()
            if df.empty:
                continue
            h = hashlib.md5(df.round(2).to_csv().encode()).hexdigest()
            if last.get(mk) == h:
                continue
            last[mk] = h
            info = sn.get("runs", {}).get(mk)
            if info:
                out[mk][dt.datetime.fromisoformat(info["init"])] = (df, info["src"])
            else:
                out[mk][infer_init(mk, when)] = (df, "inferred")
    return {mk: dict(sorted(v.items())) for mk, v in out.items() if v}


def find_prior(runs, latest, hours, tol=3):
    """Run initialised `hours` before `latest`: (init, df, 'exact'|'approx') or None. Never returns the latest itself."""
    target = latest - dt.timedelta(hours=hours)
    cands = [(abs((k - target).total_seconds()) / 3600, k) for k in runs if k < latest]
    if not cands:
        return None
    gap, k = min(cands)
    return (k, runs[k][0], "exact" if gap < 0.5 else "approx") if gap <= tol else None
