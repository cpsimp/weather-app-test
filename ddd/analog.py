"""Analog years (no Streamlit): find past years whose recent weather, circulation, ENSO state and snow/precip regime look like now, and report what happened next.

Match components (each normalised to a similar scale, then combined with user weights):
  temp   : 3-day-smoothed daily degree-day anomaly path over the past n_obs days plus the current 2-week forecast
  tele   : AO / NAO / PNA means over the past window and over the forecast window (CPC daily indices)
  enso   : Oceanic Nino Index difference
  wx     : trailing 30-day snowfall and precipitation totals in the region
"""
from __future__ import annotations
import datetime as dt
import numpy as np, pandas as pd
from . import core as C

OUT_WEEKS = ((14, 21, "Wk3"), (21, 28, "Wk4"), (28, 35, "Wk5"), (35, 42, "Wk6"))
HORIZON = 42
IDX_NAMES = ("AO", "NAO", "PNA")
WX_DAYS = 30
PRESETS = {
    "Temperature only": dict(temp=1.0, tele=0.0, enso=0.0, wx=0.0),
    "Balanced": dict(temp=1.0, tele=0.8, enso=0.5, wx=0.4),
    "Circulation focus": dict(temp=0.7, tele=1.5, enso=0.8, wx=0.3),
}
COMPONENT_LABEL = dict(temp="Temperature path", tele="AO / NAO / PNA", enso="ENSO (ONI)", wx="Snow & precip")


# ---------------------------------------------------------------- data fetchers (network)
IDX_URLS = {
    k: [C.CPC + f"norm.daily.{k.lower()}.index.b500101.current.ascii",
        f"https://ftp.cpc.ncep.noaa.gov/mingyue/dailyTeleconMonitorDataCwlinks/norm.daily.{k.lower()}.cdas.{'z1000' if k == 'AO' else 'z500'}.19500101_current.csv"]
    for k in IDX_NAMES
}


def _parse_idx(text):
    rows = []
    for line in text.splitlines():
        p = line.replace(",", " ").split()
        if len(p) >= 4:
            try:
                rows.append((dt.date(int(p[0]), int(p[1]), int(p[2])), float(p[3])))
            except Exception:
                continue
    if len(rows) < 3000:  # maybe a csv with a date column
        try:
            import io
            df = pd.read_csv(io.StringIO(text))
            t = pd.to_datetime(df.iloc[:, 0], errors="coerce")
            v = pd.to_numeric(df.iloc[:, -1], errors="coerce")
            ok = t.notna() & v.notna()
            if ok.sum() > 3000:
                rows = list(zip(t[ok].dt.date, v[ok]))
        except Exception:
            pass
    return rows


def fetch_index_history(k):
    """Daily observed index since 1950 as a Series indexed by Timestamp. Raises if no source works."""
    err = None
    for u in IDX_URLS[k]:
        try:
            r = C.requests.get(u, timeout=60)
            r.raise_for_status()
            rows = _parse_idx(r.text)
            if len(rows) > 3000:
                s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows]), dtype=float)
                s = s[s.abs() < 50]
                return s[~s.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            err = e
    raise RuntimeError(f"{k} history unavailable ({str(err)[:60]})")


SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


def fetch_oni_table():
    """{(year, month): ONI} where month is the center month of each 3-month season."""
    txt = C.requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", timeout=30).text.strip().split("\n")
    out = {}
    for line in txt:
        p = line.split()
        if len(p) >= 4 and p[0] in SEASONS:
            try:
                out[(int(p[1]), SEASONS.index(p[0]) + 1)] = float(p[-1])
            except ValueError:
                pass
    if len(out) < 100:
        raise RuntimeError("ONI table unavailable")
    return out


def fetch_wx(reg, T, mode="load"):
    """Weighted daily precipitation and snowfall (inches) from 1991 to yesterday, using up to the 4 heaviest-weighted cities of the region."""
    w = C.wvec(reg, mode)
    cs = C.cities(reg)
    top = list(np.argsort(-w)[:4])
    P = [(*C.CITIES[cs[i]], cs[i]) for i in top]
    ww = w[top] / w[top].sum()
    base = dict(daily="precipitation_sum,snowfall_sum", precipitation_unit="inch", timezone=C.TZ)

    def ser(raw):
        out = {}
        for key in ("precipitation_sum", "snowfall_sum"):
            X = np.array([[np.nan if v is None else v for v in it["daily"][key]] for it in raw], float)
            ok = ~np.isnan(X)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[key] = (np.where(ok, X, 0) * ww[:, None]).sum(0) / np.where(ok, ww[:, None], 0).sum(0)
        return pd.DataFrame({"precip": out["precipitation_sum"], "snow": out["snowfall_sum"]}, index=raw[0]["daily"]["time"])
    parts = [ser(C.get_multi(C.ARCH, dict(base, start_date="1991-01-01", end_date=(T - dt.timedelta(days=6)).isoformat()), P)),
             ser(C.get_multi(C.FCST, dict(base, past_days=7, forecast_days=1), P))]
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s.index < T.isoformat()]


# ---------------------------------------------------------------- statistics
def _md(d):
    s = d.strftime("%m-%d")
    return "02-28" if s == "02-29" else s


def climatology(s, y0=1991, y1=2020, k=15):
    """Smoothed day-of-year mean of s (Series indexed by ISO date) over y0..y1: {MM-DD: value}."""
    idx = pd.to_datetime(s.index)
    sel = s[(idx.year >= y0) & (idx.year <= y1)]
    md = pd.to_datetime(sel.index).strftime("%m-%d")
    m = sel.groupby(md).mean().drop("02-29", errors="ignore")
    keys = sorted(m.index)
    a = m.reindex(keys).values.astype(float)
    ext = np.r_[a[-k:], a, a[:k]]
    sm = np.convolve(ext, np.ones(k) / k, mode="same")[k:-k]
    return dict(zip(keys, sm))


def anomalies(s, cl):
    """Daily anomaly Series indexed by Timestamp, continuous (gaps stay NaN)."""
    idx = pd.to_datetime(s.index)
    base = np.array([cl[_md(d)] for d in idx], float)
    a = pd.Series(s.values.astype(float) - base, index=idx)
    a = a[~a.index.duplicated(keep="last")].sort_index()
    return a.reindex(pd.date_range(a.index[0], a.index[-1], freq="D"))


def _wmean(arr, i0, i1):
    if i0 < 0:
        return np.nan
    seg = arr[i0:i1]
    return float(np.nanmean(seg)) if len(seg) and not np.isnan(seg).all() else np.nan


def _wsum(arr, i0, i1):
    if i0 < 0:
        return np.nan
    seg = arr[i0:i1]
    return float(np.nansum(seg)) if len(seg) and not np.isnan(seg).all() else np.nan


def find(hist, fcst, T, n_obs=21, shift=12, n_top=8, y0=1991, weights=None, idx_hist=None, idx_now=None, oni=None, wx=None):
    """hist: Series of daily degree-days (ISO index, through yesterday). fcst: blended forecast degree-days from T onward (ISO index).
    Optional extras: idx_hist {name: Series(Timestamp)}, idx_now {name: Series(ISO date -> value, observed then forecast)}, oni {(y, m): value}, wx DataFrame(precip, snow; ISO index).
    weights: {temp, tele, enso, wx}. Returns a dict with analogs, why-table, components used, base rates, current path."""
    W = dict(temp=1.0, tele=0.0, enso=0.0, wx=0.0)
    W.update(weights or {})
    cl = climatology(hist)
    a = anomalies(hist, cl)
    n_fc = int(min(14, len(fcst)))
    if n_fc < 7:
        raise ValueError("forecast has fewer than 7 days")
    obs_idx = pd.date_range(pd.Timestamp(T) - pd.Timedelta(days=n_obs), pd.Timestamp(T) - pd.Timedelta(days=1))
    cur_obs = a.reindex(obs_idx)
    if cur_obs.isna().sum() > 2:
        raise ValueError("not enough recent observations")
    cur_obs = cur_obs.interpolate(limit_direction="both")
    f_idx = pd.date_range(pd.Timestamp(T), periods=n_fc)
    f_anom = np.array([float(fcst.loc[d.strftime("%Y-%m-%d")]) - cl[_md(d)] for d in f_idx], float)
    cur = np.r_[cur_obs.values, f_anom]
    L = len(cur)
    sm = lambda x: pd.Series(x).rolling(3, center=True, min_periods=1).mean().values
    cur_s = sm(cur)
    wts = np.linspace(0.5, 1.5, L)
    last, first = a.index[-1], a.index[0]
    pos = lambda d: int((pd.Timestamp(d) - first).days)
    sig_t = float(np.nanstd(pd.Series(a.values).rolling(3, center=True, min_periods=1).mean().values)) or 1.0
    arrs = lambda s: s.reindex(a.index).values.astype(float)

    # ---- optional components: arrays aligned to the anomaly index, "now" feature values, and feature stds from exact-date years
    n_io = min(n_obs, 24)
    used = ["temp"] if W["temp"] > 0 else []
    feat = {}  # name -> dict(now=float, std=float, arr, kind)
    tele_names = []
    if W["tele"] > 0 and idx_hist and idx_now:
        for k in IDX_NAMES:
            if k in idx_hist and k in idx_now:
                h = arrs(idx_hist[k])
                s_now = pd.Series(idx_now[k])
                s_now.index = pd.to_datetime(s_now.index)
                past = s_now[(s_now.index >= obs_idx[0].normalize() + pd.Timedelta(days=n_obs - n_io)) & (s_now.index < pd.Timestamp(T))]
                fut = s_now[(s_now.index >= pd.Timestamp(T)) & (s_now.index < pd.Timestamp(T) + pd.Timedelta(days=n_fc))]
                if len(past) >= max(5, n_io // 2):
                    feat[f"{k} past"] = dict(now=float(past.mean()), arr=h, kind=("idx", -n_io, 0))
                if len(fut) >= 7:
                    feat[f"{k} fcst"] = dict(now=float(fut.mean()), arr=h, kind=("idx", 0, n_fc))
        tele_names = [f for f in feat]
        if tele_names:
            used.append("tele")
    if W["enso"] > 0 and oni:
        ky = max(oni)
        feat["ONI"] = dict(now=oni[ky], arr=None, kind=("oni", ky[1]))
        used.append("enso")
    wx_names = []
    if W["wx"] > 0 and wx is not None and len(wx) > 3000:
        wxt = wx.copy()
        wxt.index = pd.to_datetime(wxt.index)
        for nm_, key in (("Snow 30d (in)", "snow"), ("Precip 30d (in)", "precip")):
            h = arrs(wxt[key])
            now_ = _wsum(h, pos(pd.Timestamp(T)) - WX_DAYS, pos(pd.Timestamp(T)))
            if not np.isnan(now_):
                feat[nm_] = dict(now=now_, arr=h, kind=("wx", -WX_DAYS, 0))
                wx_names.append(nm_)
        if wx_names:
            used.append("wx")

    def value(f, c):
        k = f["kind"]
        if k[0] == "oni":
            m = k[1]
            y = c.year - 1 if m > c.month else c.year
            return oni.get((y, m), np.nan)
        i = pos(c)
        if k[0] == "idx":
            return _wmean(f["arr"], i + k[1], i + k[2])
        return _wsum(f["arr"], i + k[1], i + k[2])

    def centre(y):
        return pd.Timestamp(dt.date(y, T.month, 28 if (T.month, T.day) == (2, 29) else T.day))

    # std of each feature over the exact-date years (for normalising gaps)
    for nme, f in feat.items():
        vals = [value(f, centre(y)) for y in range(y0, T.year)]
        vals = np.array([v for v in vals if not np.isnan(v)], float)
        f["std"] = float(vals.std()) if len(vals) > 5 else np.nan
    sig_oni = float(np.std(list(oni.values()))) if oni else 1.0

    rows, best = [], {}
    for y in range(y0, T.year):
        for s_ in range(-shift, shift + 1):
            c = centre(y) + pd.Timedelta(days=s_)
            w0, w1, o1 = c - pd.Timedelta(days=n_obs), c + pd.Timedelta(days=n_fc - 1), c + pd.Timedelta(days=HORIZON - 1)
            if o1 > last or w0 < first:
                continue
            win = a.loc[w0:w1].values
            if len(win) != L or np.isnan(win).any():
                continue
            comp = {"temp": float(np.sqrt((wts * (sm(win) - cur_s) ** 2).sum() / wts.sum())) / sig_t}
            fv = {}
            z_t, z_w = [], []
            for nme, f in feat.items():
                v = value(f, c)
                fv[nme] = v
                if np.isnan(v):
                    continue
                if f["kind"][0] == "oni":
                    comp["enso"] = abs(v - f["now"]) / sig_oni
                elif f["std"] and f["std"] > 1e-6:
                    (z_t if f["kind"][0] == "idx" else z_w).append((v - f["now"]) / f["std"])
            if z_t:
                comp["tele"] = float(np.sqrt(np.mean(np.square(z_t))))
            if z_w:
                comp["wx"] = float(np.sqrt(np.mean(np.square(z_w))))
            ks = [k for k in used if k in comp and W[k] > 0]
            if not ks or ("temp" in used and "temp" not in ks):
                continue
            tot = float(np.sqrt(sum(W[k] * comp[k] ** 2 for k in ks) / sum(W[k] for k in ks)))
            if y not in best or tot < best[y][0]:
                best[y] = (tot, c, comp, fv)
    if len(best) < 3:
        raise ValueError("too few historical years with complete data")
    for y, (tot, c, comp, fv) in best.items():
        out = a.loc[c:c + pd.Timedelta(days=HORIZON - 1)].values
        r = {"Year": y, "Center": c.strftime("%Y-%m-%d"), "Score": tot, "Path": a.loc[c - pd.Timedelta(days=n_obs):c + pd.Timedelta(days=HORIZON - 1)].values,
             "comp": comp, "feat": fv}
        for lo, hi, lab in OUT_WEEKS:
            r[lab] = float(np.nansum(out[lo:hi]))
        r["Wk3-6"] = sum(r[lab] for _, _, lab in OUT_WEEKS)
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("Score").reset_index(drop=True)
    top = df.head(n_top)
    allr = []
    for y in range(y0, T.year):
        c = centre(y)
        if c + pd.Timedelta(days=HORIZON - 1) <= last:
            seg = a.loc[c:c + pd.Timedelta(days=HORIZON - 1)].values
            if len(seg) == HORIZON and not np.isnan(seg).any():
                allr.append({lab: float(seg[lo:hi].sum()) for lo, hi, lab in OUT_WEEKS})
    return dict(analogs=top, all=df, cur=pd.Series(cur, index=list(obs_idx) + list(f_idx)), n_obs=n_obs, n_fc=n_fc, base=pd.DataFrame(allr), cl=cl,
                used=used, feat_now={k: v["now"] for k, v in feat.items()}, weights={k: W[k] for k in used})
