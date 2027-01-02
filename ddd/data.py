"""Cached data loaders shared by every page (one cache entry serves all pages)."""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, streamlit as st
import json
from . import core as C, runs as R, trader as TR, pre as PRE, score as SC, analog as AN, hist as HI, maps as MP, load as LD, spread as SP

REGS = list(C.REG)


def today():
    return C.today_est()


# ---------------------------------------------------------------- precomputed files written by the snapshot job
@st.cache_data(ttl=600, show_spinner=False)
def _read_json(path, mtime):
    return json.loads(open(path).read())


def _pre(rel, fresh=True, max_h=14):
    """Saved JSON from data/, or None if missing, or (when fresh) not from today's ET date / older than max_h hours."""
    f = C.DATA / rel
    if not f.exists():
        return None
    try:
        d = _read_json(str(f), f.stat().st_mtime)
    except Exception:
        return None
    if fresh:
        try:
            age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(d["run"])).total_seconds() / 3600
        except Exception:
            return None
        if d.get("T") != today().isoformat() or age > max_h:
            return None
    return d


def pre_status():
    """(name, present, fresh, run-iso) for the Status page."""
    out = []
    for rel in ("pre/odds.json", "pre/weeks.json", "pre/spread.json", "pre/extras.json", "obs.json", "score.json", "maps/grid.json", "maps/ens.json", "maps/z500.json", "maps/norm.json"):
        raw, fr = _pre(rel, fresh=False), _pre(rel)
        out.append((rel, raw is not None, fr is not None, (raw or {}).get("run") or (raw or {}).get("T")))
    return out


def snap_start(name):
    return C.load_snap(name)["start"]


@st.cache_data(ttl=600, show_spinner=False)
def score():
    return _pre("score.json", fresh=False)


@st.cache_data(ttl=600, show_spinner=False)
def blends(snap_name, mode):
    s = C.load_snap(snap_name)
    return {r: C.blend_daily(C.snap_models(s, r, mode), s["start"]) for r in REGS}


@st.cache_data(ttl=600, show_spinner=False)
def snap_models(snap_name, reg, mode):
    s = C.load_snap(snap_name)
    mm = C.snap_models(s, reg, mode)
    return mm, C.blend_daily(mm, s["start"])


@st.cache_data(ttl=600, show_spinner=False)
def store_all(mode):
    return R.run_store_multi(REGS, mode=mode)


@st.cache_data(ttl=900, show_spinner=False)
def history(reg, limit, mode):
    return R.run_store(reg, limit, mode)


@st.cache_data(ttl=86400, show_spinner=False)
def norm(reg, mode):
    try:
        return C.fetch_norm(reg, mode=mode)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def _events_live(reg):
    return C.fetch_events(reg)


def events(reg):
    p = _pre("pre/extras.json")
    if p and reg in (p.get("events") or {}):
        e = p["events"][reg]
        fx = pd.DataFrame(e["fx"], columns=["date", "snow", "rain", "hi", "lo", "gust"])
        for c in fx.columns[1:]:
            fx[c] = pd.to_numeric(fx[c], errors="coerce")
        return fx, e["al"]
    return _events_live(reg)


def indices():
    p = _pre("pre/extras.json")
    if p and p.get("idx"):
        ser = {k: pd.Series(v).sort_index() for k, v in p["idx"]["series"].items()}
        return ser, HI.latest_oni(), []
    return _indices_live()


@st.cache_data(ttl=3600, show_spinner=False)
def _indices_live():
    out, errs = {}, []
    for k in C.IDX:
        try:
            out[k] = C.fetch_index(k)
        except Exception as e:
            errs.append(f"{k}: {str(e)[:60]}")
    return out, HI.latest_oni(), errs


def models(reg, start_iso):
    """Same shape as live_models, from the files the snapshot job saved (instant). Live downloads only when those are missing or out of date."""
    p, names = _pre("pre/weeks.json"), C.list_snaps()
    if p and names:
        sn = C.load_snap(names[-1])
        res = {}
        if sn["run"] == p["run"] and sn["start"] == start_iso:
            for md in C.MODES:
                daily = C.snap_models(sn, reg, md)
                for mk, wk in p["data"][md].get(reg, {}).items():
                    if mk in daily:
                        res.setdefault(mk, {})[md] = (daily[mk][0], {int(w): v for w, v in wk.items()})
        if res:
            gone = [C.MODELS[mk][0] for mk in C.MODELS if mk not in res]
            when = dt.datetime.fromisoformat(sn["run"]).astimezone(C.ZoneInfo(C.TZ))
            return res, ([f"Missing from the latest snapshot for this region: {', '.join(gone)}"] if gone else []), f"{when:%H:%M ET}"
    return live_models(reg, start_iso)


def obs_age():
    """Days the saved observations trail yesterday (0 = current), or None if there are none."""
    o = _pre("obs.json", fresh=False)
    return (today() - dt.timedelta(days=1) - dt.date.fromisoformat(o["through"])).days if o else None


def job():
    return _pre("job.json", fresh=False)


@st.cache_data(ttl=10800, show_spinner="Loading models…")
def live_models(reg, start_iso):
    """Both weightings for every model from one download each: ({model: {mode: (daily, weeks)}}, errors, as-of)."""
    start, res, errs = dt.date.fromisoformat(start_iso), {}, []
    with ThreadPoolExecutor(3) as ex:
        futs = {mk: ex.submit(C.fetch_model_modes, reg, mk, start) for mk in C.MODELS}
    for mk, f in futs.items():
        try:
            res[mk] = f.result()
        except Exception as e:
            errs.append(f"{C.MODELS[mk][0]}: {str(e)[:70]}")
    return res, errs, dt.datetime.now(C.ZoneInfo(C.TZ)).strftime("%H:%M ET")


@st.cache_data(ttl=3600, show_spinner="Loading observed weather…")
def _actual_live(reg, start_iso, mode):
    return C.actual_dd(reg, start_iso, mode, today())


def actual(reg, start_iso, mode):
    obs = _pre("obs.json", fresh=False)
    if obs:
        got = PRE.actual_from_obs(reg, start_iso, mode, today(), obs)
        if got is not None:
            return got
    return _actual_live(reg, start_iso, mode)


def season(reg, start_iso, mode):
    """Observed degree-days for a long span: the saved history plus obs.json. Downloads only if those leave a gap."""
    h = hist_dd(reg, mode)
    if h is not None:
        h = h[h.index >= start_iso]
        if len(h) and h.notna().all().all():
            return h
    return _actual_live(reg, start_iso, mode)


@st.cache_data(ttl=3600, show_spinner=False)
def ens_raw(reg, mk, start_iso):
    t, Tc = C.fetch_raw_members(reg, mk, dt.date.fromisoformat(start_iso))
    return list(t), Tc


def ens_members(reg, mks, mode, start_iso):
    """{model: (times, (Tw, H, Cd))} weighted for this weighting. Models that fail are skipped."""
    out = {}
    for mk in mks:
        try:
            t, Tc = ens_raw(reg, mk, start_iso)
            if len(t) and Tc.size:
                out[mk] = (t, C.weigh(Tc, C.wvec(reg, mode)))
        except Exception:
            pass
    return out


def spread_saved(mode):
    """True when the snapshot job's ensemble spread is current for every region."""
    p = _pre("pre/spread.json")
    return bool(p) and all(r in p["data"].get(mode, {}) for r in REGS)


def spread(reg, mode, scan=False):
    """Weekly P10 / P90, tail shares and the fan chart (see spread.build): saved by the snapshot job, else from live members. scan: only the two-model scan is needed."""
    p = _pre("pre/spread.json")
    if p and reg in p["data"].get(mode, {}):
        return SP.from_json(p["data"][mode][reg])
    return SP.build(ens_members(reg, SP.SCAN_MODELS if scan else SP.MODELS, mode, today().isoformat()))


@st.cache_data(ttl=3600, show_spinner="Loading daily highs and lows…")
def extremes(reg, mode, start_iso):
    out = {}
    for mk in ("ecens", "gefs"):
        try:
            out[mk] = TR.fetch_extremes(reg, mk, dt.date.fromisoformat(start_iso), mode)
        except Exception:
            pass
    return out


@st.cache_data(ttl=3600, show_spinner="Loading basin forecasts…")
def _basins_live():
    return TR.fetch_basins()


def basins():
    p = _pre("pre/extras.json")
    if p and p.get("basins"):
        b = p["basins"]
        return b["t"], PRE.arr(b["lows"]), PRE.arr(b["snow"]), PRE.arr(b["gust"])
    return _basins_live()


@st.cache_data(ttl=3600, show_spinner="Loading ensemble wind and solar…")
def _renew_live(zone, mk, start_iso):
    return TR.fetch_renew(zone, mk, dt.date.fromisoformat(start_iso))


def renew(zone, start_iso, mks=("ecens", "aifs", "gefs")):
    out, errs = {}, []
    p = _pre("pre/extras.json")
    saved = ((p or {}).get("renew") or {}).get(zone, {}) if start_iso == today().isoformat() else {}
    for mk in mks:
        if mk in saved:
            v = saved[mk]
            out[mk] = (list(v["dates"]), PRE.arr(v["wind"]), PRE.arr(v["solar"]))
            continue
        try:
            out[mk] = _renew_live(zone, mk, start_iso)
        except Exception as e:
            errs.append(f"{C.MODELS[mk][0]}: {str(e)[:60]}")
    return out, errs


def odds_models(reg, mode):
    """Stored member totals {model: {period: {hdd, cdd}}} for the odds tables, or None."""
    p = _pre("pre/odds.json")
    try:
        m = p["data"][mode][reg]
        return m if m else None
    except Exception:
        return None


def extreme_frames(reg, mode):
    """{'low': DataFrame, 'high': DataFrame} of daily P10 / mean / P90 / extreme, or None."""
    p = _pre("pre/extras.json")
    try:
        e = p["ext"][reg][mode]
        if e["low"] and e["high"]:
            return {"low": pd.DataFrame(e["low"]), "high": pd.DataFrame(e["high"])}
    except Exception:
        pass
    ex = extremes(reg, mode, today().isoformat())
    if not ex:
        return None
    return {"low": TR.extremes_frame(ex, False), "high": TR.extremes_frame(ex, True)}


@st.cache_data(ttl=600, show_spinner=False)
def hist_dd(reg, mode):
    """Weighted daily HDD/CDD since 1991 from the saved history files (None until every city of the region has been saved)."""
    return HI.region_dd(reg, mode, today(), _pre("obs.json", fresh=False))


def hist_status():
    return HI.status(today())


def desk(mode, col, hours):
    T = today()
    return TR.desk(REGS, store_all(mode), mode, T, col, hours, lambda r: norm(r, mode))


def load_fit():
    return _pre("load_fit.json", fresh=False)


def load_outlook(reg, mode, bl, hours=0):
    """GW outlook for a blend (see load.outlook); hours > 0 adds the change vs the run that much earlier. None where there is no load fit."""
    fit = load_fit()
    if not LD.has(fit, reg, mode):
        return None
    Ti, yday = today().isoformat(), (today() - dt.timedelta(days=1)).isoformat()
    h = hist_dd(reg, mode)
    before = tuple(h.loc[yday, ["hdd", "cdd"]]) if h is not None and yday in h.index and h.loc[yday].notna().all() else None
    lc = lp = None
    if hours:
        cr, pr, _ = R.pair(reg, hours, store_all(mode).get(reg, {}), mode=mode)
        lc, lp = C.like_for_like(cr, pr, Ti)
    return LD.outlook(fit, reg, mode, bl[bl.index >= Ti], norm(reg, mode), before, lc, lp)


@st.cache_data(ttl=3600, show_spinner=False)
def idx_hist():
    """({name: daily Series since 1991}, problems) from the saved history file."""
    out = HI.load_indices()
    return out, ([] if out else ["AO / NAO / PNA history has not been saved yet"])


@st.cache_data(ttl=3600, show_spinner=False)
def oni_table():
    return HI.load_oni()


@st.cache_data(ttl=3600, show_spinner=False)
def wx_hist(reg, mode):
    return HI.region_wx(reg, mode, today(), _pre("obs.json", fresh=False))


def maps_data():
    """Stored map grid (rebuilt once a day by the snapshot job), or None. Not date-checked: the page shows its age."""
    return _pre("maps/grid.json", fresh=False)


def map_states():
    p = _pre("maps/states.json", fresh=False)
    return p["lines"] if p else None


@st.cache_data(show_spinner=False)
def map_lattice():
    """(lons, lats, land mask) of the fine lattice the maps are drawn on."""
    lons, lats = MP.fine_lattice()
    LO, LA = np.meshgrid(lons, lats)
    return lons, lats, MP.land_mask(LO, LA)


def map_extra(name):
    """name: ens, z500 or norm (files written by the snapshot job)."""
    return _pre(f"maps/{name}.json", fresh=False)
