import datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from ddd import core as C, trader as TR, maps as MP, ui, data as D

T = C.today_est()
st.title("🗺️ Maps")
M = D.maps_data()
if not M:
    st.info("Maps are built once a day by the snapshot job. Run the model-snapshot workflow once and they will appear.")
    st.stop()

T = dt.date.fromisoformat(M["T"])  # day 1 of the stored grid: weeks, labels and normals all count from here, not from today
if (C.today_est() - T).days > 1:
    st.warning(f"These maps were built on {T:%a %b %d}, so week 1 starts then. Newer ones are made by the daily snapshot job (see Status).")
pts = np.array(M["pts"], float)
dates = M.get("dates") or []
S = M.get("seasonal")
have = [k for k in ("ecmwf", "gfs") if k in M["models"]]
try:
    age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(M["run"])).total_seconds() / 3600
    st.caption(f"Grid built {M['run'][:16]}Z ({age:.0f}h ago). Weeks 1-2: ECMWF IFS and GFS point forecasts on a 1.5° grid. Weeks 3-6: EC 46-day ensemble mean on a coarser 6° grid.")
except Exception:
    pass

KINDS = ["HDD", "CDD", "Temperature", "Min temp", "Snowfall", "Precip", "Gusts", "Model diff", "Probability", "500 mb"]
kind = st.segmented_control("Map", KINDS, default="HDD" if st.session_state.get("_met", "HDD") == "HDD" else "CDD", key="mp_kind", label_visibility="collapsed") or "HDD"

WEEKS = ["Wk1", "Wk2", "Wk3", "Wk4", "Wk5", "Wk6"]
PER = {"Days 1-3": (0, 3), "Days 1-7": (0, 7), "Days 8-14": (7, 14), "Days 1-16": (0, 16)}


def wk_label(w):
    a = T + dt.timedelta(days=7 * (w - 1))
    return f"{a:%b %d} to {a + dt.timedelta(days=6):%b %d}"


# explicit scales (Plotly's named "RdBu" runs blue to red, the opposite of other libraries, so names are avoided for diverging maps)
BLUE_RED = [[0, "#2166ac"], [0.25, "#92c5de"], [0.5, "#f2f2f2"], [0.75, "#f4a582"], [1, "#b2182b"]]
RED_BLUE = [[1 - a, c] for a, c in reversed(BLUE_RED)]
N = D.map_extra("norm")
n_have = len(N["rows"]) if N else 0
NEED = 20
norm_ready = n_have >= NEED
vs_norm = False
ANOM_CS = None
lons, lats, land = D.map_lattice()
states = D.map_states()


def basemap(fig, xr, yr, ratio):
    ox, oy = [p[0] for p in MP.US], [p[1] for p in MP.US]
    fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines", line=dict(color="rgba(255,255,255,.7)", width=1), hoverinfo="skip", showlegend=False))
    if states:
        xs_, ys_ = [], []
        for ln in states:
            xs_ += [p[0] for p in ln] + [None]
            ys_ += [p[1] for p in ln] + [None]
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="lines", line=dict(color="rgba(255,255,255,.3)", width=0.6), hoverinfo="skip", showlegend=False))
    fig.update_layout(template="plotly_dark", height=450, margin=dict(l=0, r=0, t=40, b=40), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False, range=xr)
    fig.update_yaxes(visible=False, range=yr, scaleanchor="x", scaleratio=ratio)


if kind == "Probability":
    E = D.map_extra("ens")
    if not MP.ens_ok(E):
        st.info("The ensemble grid is missing or only partly downloaded. It is built once a day by the snapshot job, which tries again on its next run.")
        st.stop()
    T = dt.date.fromisoformat(E["T"])
    c1, c2, c3 = st.columns(3)
    ptype = c1.selectbox("Chance that", ["Week HDD is above normal", "Week CDD is above normal", "Coldest low is at or below", "Snowfall is at or above"], key="mp_pt")
    w = int(c2.selectbox("Week", ["Wk1", "Wk2"], key="mp_pw")[2])
    ep = np.array(E["pts"], float)
    rows = E["wk"][str(w)]
    thr = None
    if ptype.startswith("Coldest"):
        thr = c3.slider("Temperature (°F)", -20, 40, 20, key="mp_pthr")
    elif ptype.startswith("Snow"):
        thr = c3.selectbox("Inches", [0.1, 0.5, 1.0, 2.0, 4.0, 6.0], index=2, key="mp_psn")
    nv = None
    if "above normal" in ptype:
        v = "h" if "HDD" in ptype else "c"
        nv = MP.norm_at(N, v, T + dt.timedelta(days=7 * (w - 1)), 7, "sum", ep[:, 0], ep[:, 1]) if norm_ready else None
        if nv is None:
            st.info(f"Needs the daily normals ({n_have} of about 52 points built). Run the build-normals workflow once on GitHub (Actions tab).")
            st.stop()
    key = {"HDD": "hdd", "CDD": "cdd"}.get(ptype.split()[1], None) if "above normal" in ptype else ("tmin" if ptype.startswith("Coldest") else "snow")
    prob = []
    for i, row in enumerate(rows[key]):
        a = np.array([x for x in row if x is not None], float)
        if len(a) < 10:
            prob.append(np.nan)
        elif nv is not None:
            prob.append(float((a > nv[i]).mean() * 100))
        elif key == "tmin":
            prob.append(float((a <= thr).mean() * 100))
        else:
            prob.append(float((a >= thr).mean() * 100))
    prob = np.array(prob)
    z = np.where(land, MP.blur(MP.idw(ep[:, 0], ep[:, 1], prob, lons, lats), 2), np.nan)
    fig = go.Figure()
    fig.add_trace(go.Contour(x=lons, y=lats, z=np.clip(z, 0, 100), colorscale=RED_BLUE if "HDD" in ptype else ("YlOrRd" if "CDD" in ptype else "YlGnBu"), zmin=0, zmax=100, ncontours=20,
                             contours=dict(coloring="fill", showlines=False), line=dict(width=0), connectgaps=False,
                             colorbar=dict(orientation="h", y=-0.06, x=0.5, xanchor="center", len=0.85, thickness=10, title=dict(text="% of ensemble members", side="top")), hovertemplate="%{z:.0f}%<extra></extra>"))
    basemap(fig, [-125.5, -66.0], [24.0, 49.8], 1.28)
    fig.update_layout(title=dict(text=f"Chance that {ptype.lower()}" + (f" {thr}{'°F' if key == 'tmin' else ' in'}" if thr is not None else "") + f", {wk_label(w)}<br><sup>EC ENS members, {MP.ENS_MODEL}, 6° grid</sup>", x=0.01, font=dict(size=15)))
    st.plotly_chart(fig, width="stretch")
    st.caption("Share of the 51 ECMWF ensemble members that meet the condition. 50% means a coin flip; on the HDD map blue means likely colder than normal. Snowfall and low-temperature thresholds apply to the whole week (sum of snowfall, coldest daily low).")
    st.stop()

if kind == "500 mb":
    Z = D.map_extra("z500")
    if not Z:
        st.info("The 500 mb grid is built once a day by the snapshot job. Run the workflow once and it will appear.")
        st.stop()
    T = dt.date.fromisoformat(Z["T"])
    zp, zd = np.array(Z["pts"], float), Z["dates"]
    c1, c2 = st.columns(2)
    zper = c1.selectbox("Period", ["Wk1 mean", "Wk2 mean", "Day"], key="mp_zper")
    zmod = c2.selectbox("Model", ["ECMWF", "GFS", "GFS minus ECMWF"], key="mp_zmod")
    zday = st.slider("Forecast day", 1, len(zd), 1, key="mp_zday") if zper == "Day" else None

    def zfield(m):
        A = np.array([[np.nan if x is None else x for x in r] for r in Z["models"][m]], float)
        if zper == "Day":
            return A[:, zday - 1]
        w = int(zper[2])
        return np.nanmean(A[:, 7 * (w - 1):7 * w], axis=1)

    diff = zmod.startswith("GFS minus")
    v = zfield("gfs") - zfield("ecmwf") if diff else zfield(zmod.lower())
    zl, zt = MP.z_lattice()
    f = MP.blur(MP.idw(zp[:, 0], zp[:, 1], v, zl, zt, k=6), 1)
    fig = go.Figure()
    if diff:
        m = max(2.0, float(np.nanpercentile(np.abs(f), 98)))
        fig.add_trace(go.Contour(x=zl, y=zt, z=f, colorscale=BLUE_RED, zmin=-m, zmax=m, contours=dict(coloring="fill", showlines=False), line=dict(width=0),
                                 colorbar=dict(orientation="h", y=-0.06, x=0.5, xanchor="center", len=0.85, thickness=10, title=dict(text="dam", side="top")), hovertemplate="%{z:.1f} dam<extra></extra>"))
    else:
        fig.add_trace(go.Contour(x=zl, y=zt, z=f, colorscale="RdYlBu_r", zmin=486, zmax=594, contours=dict(coloring="fill", showlines=False, start=486, end=594, size=6), line=dict(width=0),
                                 colorbar=dict(orientation="h", y=-0.06, x=0.5, xanchor="center", len=0.85, thickness=10, title=dict(text="500 mb height (dam)", side="top")), hovertemplate="%{z:.0f} dam<extra></extra>"))
        fig.add_trace(go.Contour(x=zl, y=zt, z=f, showscale=False, contours=dict(coloring="lines", showlabels=True, start=486, end=594, size=6, labelfont=dict(size=10, color="white")),
                                 line=dict(color="rgba(0,0,0,.65)", width=0.8), hoverinfo="skip"))
    basemap(fig, [-170, -50], [20, 70], 1.45)
    when = f"day {zday} ({zd[zday - 1]})" if zday else f"{zper.split()[0]}, {wk_label(int(zper[2]))}"
    fig.update_layout(title=dict(text=f"500 mb height{' difference' if diff else ''}, {when}<br><sup>{zmod}, 12Z values, 5° grid</sup>", x=0.01, font=dict(size=15)))
    st.plotly_chart(fig, width="stretch")
    st.caption("Ridges (warm colors, high heights) usually bring warmth downstream; troughs (blue, low heights) bring cold. Weekly maps average the 12Z heights. No anomaly shading yet, so compare the pattern with what you know of the season.")
    st.stop()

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
if kind in ("HDD", "CDD", "Temperature"):
    if norm_ready:
        vs_norm = st.toggle(f"Vs normal ({MP.NORM_YEARS[0]}-{MP.NORM_YEARS[1]} average)", value=kind in ("HDD", "CDD"), key=f"mp_vs_{kind}")
        if vs_norm:
            ANOM_CS = RED_BLUE if kind == "HDD" else BLUE_RED
    else:
        st.toggle(f"Vs normal ({MP.NORM_YEARS[0]}-{MP.NORM_YEARS[1]} average)", value=False, disabled=True, key=f"mp_vsx_{kind}")
        st.caption(f"Showing totals for now. The difference-from-normal view turns on by itself once the normals are built ({n_have} of {NEED} points needed, about 52 in all; run the build-normals workflow once on GitHub (Actions tab, Run workflow). It only needs to run once).")
show_cities = o1.toggle("Cities", value=True, key="mp_cities")
show_labels = o2.toggle("City names", value=False, key="mp_labels")
show_basins = o3.toggle("Gas basins", value=kind in ("HDD", "Min temp", "Gusts"), key="mp_basins")

CS = {"HDD": "YlGnBu", "CDD": "YlOrRd", "Temperature": "RdYlBu_r", "Min temp": "RdYlBu_r", "Snowfall": "Blues", "Precip": "Greens", "Gusts": "Purples", "Model diff": BLUE_RED, "Probability": "YlGnBu"}
mk = lambda m: m.lower() if m != "Blend" else "Blend"


def _build(kind, period, model, day=1, dvar="HDD"):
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
        sign = -1.0 if dvar == "HDD" else 1.0  # so red always means GFS warmer
        return la, lo, sign * (MP.reduce(a, 7 * (w - 1), 7 * w, how) - MP.reduce(b, 7 * (w - 1), 7 * w, how)), ("°F" if dvar == "Temperature" else "degree-days"), 1, f"GFS minus ECMWF, {dvar}, {period}" + (" (red = GFS warmer)" if dvar == "HDD" else ""), wk_label(w)
    var, how, unit, dec = {"Min temp": ("tmin", "min", "°F", 0), "Snowfall": ("snow", "sum", "inches", 1), "Precip": ("precip", "sum", "inches", 2), "Gusts": ("gust", "max", "mph", 0)}[kind]
    A = MP.daily_field(M, var, mk(model))
    if A is None:
        return None
    a, b = PER[period]
    lab = {"Min temp": "Coldest low", "Snowfall": "Snowfall total", "Precip": "Precipitation total", "Gusts": "Peak gust"}[kind]
    return la, lo, MP.reduce(A, a, b, how), unit, dec, f"{lab}, {period.lower()}", (f"{dates[a]} to {dates[min(b, len(dates)) - 1]}" if dates else "")


def build(kind, period, model, day=1, dvar="HDD", vs=False):
    r = _build(kind, period, model, day, dvar)
    if r is None or not vs or kind not in ("HDD", "CDD", "Temperature"):
        return r
    la, lo, v, unit, dec, title, sub = r
    if kind == "Temperature":
        nv = MP.norm_at(N, "t", T + dt.timedelta(days=day - 1), 1, "mean", la, lo)
    else:
        w = int(period[2])
        nv = MP.norm_at(N, kind[0].lower(), T + dt.timedelta(days=7 * (w - 1)), 7, "sum", la, lo)
    if nv is None:
        return None
    return la, lo, v - nv, unit, 1, title + " vs normal", sub + f"  (normal = {MP.NORM_YEARS[0]}-{MP.NORM_YEARS[1]} average)"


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


def draw(r, zmin, zmax, height=430, bar=True, cs=None):
    la, lo, v, unit, dec, title, sub = r
    fig = go.Figure()
    cb = dict(orientation="h", y=-0.06, x=0.5, xanchor="center", len=0.85, thickness=10, title=dict(text=unit, side="top")) if bar else None
    hov = f"%{{z:.{dec}f}} {unit}<extra></extra>"
    if style == "Smooth":
        z = MP.blur(MP.idw(la, lo, v, lons, lats), 2)
        z = np.where(land, z, np.nan)
        fig.add_trace(go.Contour(x=lons, y=lats, z=z, colorscale=cs or CS[kind], zmin=zmin, zmax=zmax, ncontours=18, contours=dict(coloring="fill", showlines=False),
                                 line=dict(width=0), connectgaps=False, showscale=bar, colorbar=cb, hovertemplate=hov))
    else:
        xs, ys, Z = cell_grid(la, lo, v)
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=Z, colorscale=cs or CS[kind], zmin=zmin, zmax=zmax, zsmooth=False, showscale=bar, colorbar=cb, hovertemplate=hov))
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
    rs = [(w, build(kind, w, "Blend", vs=vs_norm, **kw)) for w in (WEEKS if S else WEEKS[:2])]
    rs = [(w, r) for w, r in rs if r is not None]
    if not rs:
        st.info("No data for this map.")
        st.stop()
    zmin, zmax = zrange([r[2] for _, r in rs], "Model diff" if vs_norm else kind)
    for i, (w, r) in enumerate(rs):
        st.plotly_chart(draw(r, zmin, zmax, height=330, bar=(i == len(rs) - 1), cs=ANOM_CS), width="stretch")
    st.caption("All weeks share one color scale. Weeks 1-2 are blended deterministic forecasts; weeks 3-6 are the EC 46-day ensemble mean on a coarser grid, so they are smoother and less certain.")
else:
    r = build(kind, period, model, vs=vs_norm, **kw)
    if r is None:
        st.info("This map isn't available from the stored data (for example, the model didn't return that variable, or the EC 46-day weeks weren't built). Check the Status page.")
        st.stop()
    zmin, zmax = zrange([r[2]], "Model diff" if vs_norm else kind)
    st.plotly_chart(draw(r, zmin, zmax, cs=ANOM_CS), width="stretch")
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
        st.dataframe(tbl.style.format({f"Value ({r[3]})": f"{{:.{r[4]}f}}"}), hide_index=True, width="stretch")
        st.caption("Interpolated from the nearest grid points, so treat it as approximate for a single city.")
    st.caption("Smooth view interpolates the grid points; Grid cells shows the raw 1.5° cells. State lines come from a public boundary file when it could be downloaded. "
               "No terrain detail: mountains and coasts are smoothed.")
