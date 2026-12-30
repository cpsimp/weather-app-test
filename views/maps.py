import datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from ddd import core as C, trader as TR, maps as MP, ui, data as D

T = C.today_est()
st.title("🗺️ Maps")
M = D.maps_data()
if not M:
    st.info("Maps are built by the snapshot job on its 08Z and 20Z runs (with the updated snapshot.py in the repo). Run the model-snapshot workflow once and they will appear.")
    st.stop()

pts = np.array(M["pts"], float)
dates = M.get("dates") or []
S = M.get("seasonal")
have = [k for k in ("ecmwf", "gfs") if k in M["models"]]
try:
    age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(M["run"])).total_seconds() / 3600
    st.caption(f"Grid built {M['run'][:16]}Z ({age:.0f}h ago). Weeks 1-2: ECMWF IFS and GFS point forecasts on a 1.5° grid. Weeks 3-6: EC 46-day ensemble mean on a coarser 3° grid.")
except Exception:
    pass

KINDS = ["HDD", "CDD", "Temperature", "Min temp", "Snowfall", "Precip", "Gusts", "Model diff"]
kind = st.segmented_control("Map", KINDS, default="HDD" if st.session_state.get("_met", "hdd") == "hdd" else "CDD", key="mp_kind", label_visibility="collapsed") or "HDD"

WEEKS = ["Wk1", "Wk2", "Wk3", "Wk4", "Wk5", "Wk6"]
PER = {"Days 1-3": (0, 3), "Days 1-7": (0, 7), "Days 8-14": (7, 14), "Days 1-16": (0, 16)}


def wk_label(w):
    a = T + dt.timedelta(days=7 * (w - 1))
    return f"{a:%b %d} to {a + dt.timedelta(days=6):%b %d}"


# ---- controls
c1, c2 = st.columns(2)
model = "Blend"
period = None
if kind in ("HDD", "CDD"):
    opts = WEEKS + ["All weeks"] if S else WEEKS[:2] + ["All weeks"]
    period = c1.selectbox("Period", opts, index=0, key="mp_wk")
    if period in ("Wk1", "Wk2"):
        model = c2.selectbox("Model", ["Blend"] + [k.upper() if k == "gfs" else "ECMWF" for k in have], key="mp_model")
elif kind == "Temperature":
    day = c1.slider("Forecast day", 1, max(1, len(dates)), 1, key="mp_day")
    model = c2.selectbox("Model", ["Blend"] + [k.upper() if k == "gfs" else "ECMWF" for k in have], key="mp_model")
elif kind == "Model diff":
    dvar = c1.selectbox("Compare", ["HDD", "CDD", "Temperature"], key="mp_dvar")
    period = c2.selectbox("Period", ["Wk1", "Wk2"], key="mp_dwk")
else:
    period = c1.selectbox("Period", list(PER), index=1, key="mp_per")
    model = c2.selectbox("Model", ["Blend"] + [k.upper() if k == "gfs" else "ECMWF" for k in have], key="mp_model")
style = st.segmented_control("Style", ["Smooth", "Grid cells"], default="Smooth", key="mp_style", label_visibility="collapsed") or "Smooth"
o1, o2, o3 = st.columns(3)
show_cities = o1.toggle("Cities", value=True, key="mp_cities")
show_labels = o2.toggle("City names", value=False, key="mp_labels")
show_basins = o3.toggle("Gas basins", value=kind in ("HDD", "Min temp", "Gusts"), key="mp_basins")

lons, lats, land = D.map_lattice()
states = D.map_states()
CS = {"HDD": "YlGnBu", "CDD": "YlOrRd", "Temperature": "RdYlBu_r", "Min temp": "RdYlBu_r", "Snowfall": "Blues", "Precip": "Greens", "Gusts": "Purples", "Model diff": "RdBu_r"}
mk = lambda m: m.lower() if m != "Blend" else "Blend"


def build(kind, period, model, day=1, dvar="HDD"):
    """-> (lat[], lon[], vals[], unit, decimals, title, subtitle) or None if the data for this choice isn't available."""
    la, lo = pts[:, 0], pts[:, 1]
    if kind in ("HDD", "CDD"):
        v = kind.lower()
        if period in ("Wk1", "Wk2"):
            A = MP.daily_field(M, v, mk(model))
            if A is None:
                return None
            w = int(period[2])
            return la, lo, MP.reduce(A, 7 * (w - 1), 7 * w, "sum"), "degree-days", 0, f"{kind}, {period}", wk_label(w)
        if S:
            w = int(period[2])
            arr = S.get(v, {}).get(str(w))
            if arr is None:
                return None
            sp = np.array(S["pts"], float)
            return sp[:, 0], sp[:, 1], np.array([np.nan if x is None else x for x in arr], float), "degree-days", 0, f"{kind}, {period} (EC 46-day)", wk_label(w)
        return None
    if kind == "Temperature":
        A = MP.daily_field(M, "tmean", mk(model))
        if A is None or day > A.shape[1]:
            return None
        return la, lo, A[:, day - 1], "°F", 0, f"Mean temperature, day {day}", dates[day - 1] if dates else ""
    if kind == "Model diff":
        a, b = (MP.daily_field(M, dvar.lower() if dvar != "Temperature" else "tmean", k) for k in ("GFS", "ECMWF"))
        if a is None or b is None:
            return None
        w = int(period[2])
        how = "mean" if dvar == "Temperature" else "sum"
        return la, lo, MP.reduce(a, 7 * (w - 1), 7 * w, how) - MP.reduce(b, 7 * (w - 1), 7 * w, how), ("°F" if dvar == "Temperature" else "degree-days"), 1, f"GFS minus ECMWF, {dvar}, {period}", wk_label(w)
    var, how, unit, dec = {"Min temp": ("tmin", "min", "°F", 0), "Snowfall": ("snow", "sum", "inches", 1), "Precip": ("precip", "sum", "inches", 2), "Gusts": ("gust", "max", "mph", 0)}[kind]
    A = MP.daily_field(M, var, mk(model))
    if A is None:
        return None
    a, b = PER[period]
    lab = {"Min temp": "Coldest low", "Snowfall": "Snowfall total", "Precip": "Precipitation total", "Gusts": "Peak gust"}[kind]
    return la, lo, MP.reduce(A, a, b, how), unit, dec, f"{lab}, {period.lower()}", (f"{dates[a]} to {dates[min(b, len(dates)) - 1]}" if dates else "")


def zrange(vals_list, kind):
    allv = np.concatenate([v[~np.isnan(v)] for v in vals_list if len(v)])
    if not len(allv):
        return 0, 1
    if kind == "Model diff":
        m = max(1.0, float(np.nanpercentile(np.abs(allv), 98)))
        return -m, m
    lo, hi = float(np.nanpercentile(allv, 2)), float(np.nanpercentile(allv, 98))
    if kind in ("Temperature", "Min temp"):
        return float(np.floor(lo / 5) * 5), float(np.ceil(hi / 5) * 5)
    return 0.0, max(hi, 0.1) if kind in ("Snowfall", "Precip") else float(np.ceil(hi / 10) * 10 or 1)


def cell_grid(la, lo, v):
    """Scattered lattice points -> 2D array on their own regular lattice (for the raw 'Grid cells' view)."""
    xs, ys = np.unique(np.round(lo, 2)), np.unique(np.round(la, 2))
    Z = np.full((len(ys), len(xs)), np.nan)
    xi = {x: i for i, x in enumerate(xs)}
    yi = {y: i for i, y in enumerate(ys)}
    for a, b, c in zip(la, lo, v):
        Z[yi[round(a, 2)], xi[round(b, 2)]] = c
    ok = MP.land_mask(*np.meshgrid(xs, ys))
    Z[~ok] = np.nan
    return xs, ys, Z


def draw(r, zmin, zmax, height=430, bar=True):
    la, lo, v, unit, dec, title, sub = r
    fig = go.Figure()
    cb = dict(orientation="h", y=-0.06, x=0.5, xanchor="center", len=0.85, thickness=10, title=dict(text=unit, side="top")) if bar else None
    hov = f"%{{z:.{dec}f}} {unit}<extra></extra>"
    if style == "Smooth":
        z = MP.blur(MP.idw(la, lo, v, lons, lats), 2)
        z = np.where(land, z, np.nan)
        fig.add_trace(go.Contour(x=lons, y=lats, z=z, colorscale=CS[kind], zmin=zmin, zmax=zmax, ncontours=18, contours=dict(coloring="fill", showlines=False),
                                 line=dict(width=0), connectgaps=False, showscale=bar, colorbar=cb, hovertemplate=hov))
    else:
        xs, ys, Z = cell_grid(la, lo, v)
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=Z, colorscale=CS[kind], zmin=zmin, zmax=zmax, zsmooth=False, showscale=bar, colorbar=cb, hovertemplate=hov))
    if states:
        xs_, ys_ = [], []
        for ln in states:
            xs_ += [p[0] for p in ln] + [None]
            ys_ += [p[1] for p in ln] + [None]
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="lines", line=dict(color="rgba(255,255,255,.35)", width=0.7), hoverinfo="skip", showlegend=False))
    ox, oy = [p[0] for p in MP.US], [p[1] for p in MP.US]
    fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines", line=dict(color="rgba(255,255,255,.7)", width=1), hoverinfo="skip", showlegend=False))
    for L in MP.LAKES:
        fig.add_trace(go.Scatter(x=[p[0] for p in L] + [L[0][0]], y=[p[1] for p in L] + [L[0][1]], mode="lines", line=dict(color="rgba(255,255,255,.5)", width=0.6), hoverinfo="skip", showlegend=False))
    if show_cities:
        cx, cy, cn = [c[1] for c in C.CITIES.values()], [c[0] for c in C.CITIES.values()], list(C.CITIES)
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers+text" if show_labels else "markers", text=cn if show_labels else None, textposition="top right", textfont=dict(size=9, color="white"),
                                 marker=dict(size=4, color="white", line=dict(width=0.5, color="black")), hovertext=cn, hoverinfo="text", showlegend=False))
    if show_basins:
        bn = list(TR.BASINS)
        fig.add_trace(go.Scatter(x=[TR.BASINS[b][1] for b in bn], y=[TR.BASINS[b][0] for b in bn], mode="markers+text", text=bn, textposition="bottom center", textfont=dict(size=9, color="#f0a35e"),
                                 marker=dict(size=8, symbol="diamond", color="#f0a35e", line=dict(width=0.6, color="black")), hoverinfo="text", hovertext=bn, showlegend=False))
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=0, r=0, t=40, b=0 if not bar else 40), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      title=dict(text=f"{title}<br><sup>{sub}</sup>", x=0.01, font=dict(size=15)))
    fig.update_xaxes(visible=False, range=[-125.5, -66.0], fixedrange=False)
    fig.update_yaxes(visible=False, range=[24.0, 49.8], scaleanchor="x", scaleratio=1.28)
    return fig


kw = dict(day=locals().get("day", 1), dvar=locals().get("dvar", "HDD"))
if kind in ("HDD", "CDD") and period == "All weeks":
    rs = [(w, build(kind, w, "Blend", **kw)) for w in (WEEKS if S else WEEKS[:2])]
    rs = [(w, r) for w, r in rs if r is not None]
    if not rs:
        st.info("No data for this map.")
        st.stop()
    zmin, zmax = zrange([r[2] for _, r in rs], kind)
    for i, (w, r) in enumerate(rs):
        st.plotly_chart(draw(r, zmin, zmax, height=330, bar=(i == len(rs) - 1)), use_container_width=True)
    st.caption("All weeks share one color scale. Weeks 1-2 are blended deterministic forecasts; weeks 3-6 are the EC 46-day ensemble mean on a coarser grid, so they are smoother and less certain.")
else:
    r = build(kind, period, model, **kw)
    if r is None:
        st.info("This map isn't available from the stored data (for example, the model didn't return that variable, or the EC 46-day weeks weren't built). Check the Status page.")
        st.stop()
    zmin, zmax = zrange([r[2]], kind)
    st.plotly_chart(draw(r, zmin, zmax), use_container_width=True)
    vals = r[2]
    z = MP.idw(r[0], r[1], vals, lons, lats)
    zl = z[land]
    k = st.columns(3)
    k[0].metric("Average (lower 48)", f"{np.nanmean(zl):.{r[4]}f}", r[3], delta_color="off")
    k[1].metric("Highest", f"{np.nanmax(zl):.{r[4]}f}", r[3], delta_color="off")
    k[2].metric("Lowest", f"{np.nanmin(zl):.{r[4]}f}", r[3], delta_color="off")
    with st.expander("Values at the 29 tracked cities"):
        cn = list(C.CITIES)
        cv = MP.idw(r[0], r[1], vals, np.array([C.CITIES[c][1] for c in cn]), np.array([C.CITIES[c][0] for c in cn]))
        cv = np.diag(cv) if cv.ndim == 2 else cv
        tbl = pd.DataFrame({"City": cn, f"Value ({r[3]})": cv}).sort_values(f"Value ({r[3]})", ascending=False)
        st.dataframe(tbl.style.format({f"Value ({r[3]})": f"{{:.{r[4]}f}}"}), hide_index=True, use_container_width=True)
        st.caption("Interpolated from the nearest grid points, so treat it as approximate for a single city.")
    st.caption("Smooth view interpolates the grid points; Grid cells shows the raw 1.5° cells. State lines come from a public boundary file when it could be downloaded. "
               "No terrain detail: mountains and coasts are smoothed.")
