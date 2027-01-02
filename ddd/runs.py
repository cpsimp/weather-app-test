"""Model-run bookkeeping: which cycle (init time) each stored forecast came from, and run-vs-run matching."""
from __future__ import annotations
import datetime as dt
import pandas as pd, requests
from . import core as C

META = "https://api.open-meteo.com/data/{}/static/meta.json"
META_ID = {"ecens": "ecmwf_ifs025", "aifs": "ecmwf_aifs025_ensemble", "gefs": "ncep_gefs05", "geps": "cmc_gem_geps",
           "icon": "dwd_icon_eps", "ukmo": "ukmo_global_ensemble_20km", "ec46": "ecmwf_seasonal"}  # best effort; falls back to inference
CYCLES = {"ecens": (0, 12), "aifs": (0, 6, 12, 18), "gefs": (0, 6, 12, 18), "geps": (0, 12), "icon": (0, 12), "ukmo": (0, 12), "ec46": (0,)}
MAX_BEHIND = 48  # hours: a model whose newest saved run trails the region's newest run by more than this is left out of "latest run" blends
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


def run_store_multi(regs, limit=80, mode="load"):
    """{region: {model: {init: (daily DataFrame, source)}}}; unchanged forecasts are not counted as new runs."""
    out, last = {r: {mk: {} for mk in C.MODELS} for r in regs}, {}
    for name in C.list_snaps()[-limit:]:
        sn = C.load_snap(name)
        when = dt.datetime.strptime(name, "%Y-%m-%d_%H%M").replace(tzinfo=dt.timezone.utc)
        for reg in regs:
            for mk, m in C.snap_raw(sn, reg, mode).items():
                m = {d: v for d, v in m.items() if None not in v and v[0] == v[0] and v[1] == v[1]}
                if not m or last.get((reg, mk)) == m:  # compare the saved numbers themselves: a table is only built for a new run
                    continue
                last[(reg, mk)] = m
                df = pd.DataFrame.from_dict(m, orient="index", columns=["hdd", "cdd"])
                info = sn.get("runs", {}).get(mk)
                if info:
                    out[reg][mk][dt.datetime.fromisoformat(info["init"])] = (df, info["src"])
                else:
                    out[reg][mk][infer_init(mk, when)] = (df, "inferred")
    return {r: {mk: dict(sorted(v.items())) for mk, v in d.items() if v} for r, d in out.items()}


def run_store(reg, limit=80, mode="load"):
    return run_store_multi([reg], limit, mode)[reg]


def find_prior(runs, latest, hours, tol=3):
    """Run initialised `hours` before `latest`: (init, df, 'exact'|'approx') or None. Never returns the latest itself."""
    target = latest - dt.timedelta(hours=hours)
    cands = [(abs((k - target).total_seconds()) / 3600, k) for k in runs if k < latest]
    if not cands:
        return None
    gap, k = min(cands)
    return (k, runs[k][0], "exact" if gap < 0.5 else "approx") if gap <= tol else None


def pair(reg, hours, store=None, mode="load"):
    """Latest run per model and the run initialised `hours` earlier. Returns (cur, prior, info) dicts keyed by model."""
    S = store if store is not None else run_store(reg, mode=mode)
    cur, prv, info = {}, {}, {}
    newest = max((max(rn) for rn in S.values()), default=None)
    for mk, rn in S.items():
        L = max(rn)
        if newest - L > dt.timedelta(hours=MAX_BEHIND):
            continue
        cur[mk] = rn[L][0]
        p = find_prior(rn, L, hours)
        if p:
            prv[mk] = p[1]
        info[mk] = (L, p[0] if p else None, p[2] if p else None, rn[L][1])
    return cur, prv, info


def rev_strict(cur, prev, dates, col):
    """Change vs the prior run over exactly the same valid dates. None unless EVERY date exists in both runs."""
    if cur is None or prev is None or not all(d in cur.index and d in prev.index for d in dates):
        return None
    return float(sum(cur.at[d, col] - prev.at[d, col] for d in dates))

