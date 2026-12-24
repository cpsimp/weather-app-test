"""Cached data loaders shared by every page (one cache entry serves all pages)."""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, streamlit as st
from . import core as C, runs as R, trader as TR

REGS = list(C.REG)


def today():
    return C.today_est()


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
def events(reg):
    return C.fetch_events(reg)


@st.cache_data(ttl=3600, show_spinner=False)
def indices():
    out, errs = {}, []
    for k in C.IDX:
        try:
            out[k] = C.fetch_index(k)
        except Exception as e:
            errs.append(f"{k}: {str(e)[:60]}")
    try:
        oni = C.fetch_oni()
    except Exception:
        oni = None
    return out, oni, errs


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
def actual(reg, start_iso, mode):
    return C.actual_dd(reg, start_iso, mode, today())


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
def basins():
    return TR.fetch_basins()


@st.cache_data(ttl=3600, show_spinner="Loading ensemble wind and solar…")
def renew(zone, start_iso, mks=("ecens", "aifs", "gefs")):
    out, errs = {}, []
    for mk in mks:
        try:
            out[mk] = TR.fetch_renew(zone, mk, dt.date.fromisoformat(start_iso))
        except Exception as e:
            errs.append(f"{C.MODELS[mk][0]}: {str(e)[:60]}")
    return out, errs


def desk(mode, col, hours):
    T = today()
    return TR.desk(REGS, store_all(mode), mode, T, col, hours, lambda r: norm(r, mode))
