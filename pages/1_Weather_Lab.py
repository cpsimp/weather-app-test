import datetime as dt
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, runs as R, ui

st.set_page_config(page_title="Weather Lab", page_icon="🔬", layout="wide")
ui.theme()
st.title("🔬 Weather Lab")
mode = ui.weighting()
T, regs = C.today_est(), list(C.REG)
snaps = C.list_snaps()
if not snaps:
    st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    st.stop()
ts = lambda n: dt.datetime.strptime(n, "%Y-%m-%d_%H%M")
reg = st.pills("Region", regs, default="PJM RTO", label_visibility="collapsed") or "PJM RTO"
m = st.segmented_control("Metric", ["HDD", "CDD"], default="HDD", label_visibility="collapsed") or "HDD"
col, hdd = m.lower(), m == "HDD"
LAB = {k: v[0] for k, v in C.MODELS.items()}
cur = snaps[-1]
st.caption(f"Latest snapshot {cur[:10]} {cur[11:13]}:{cur[13:]}Z · {len(snaps)} snapshots stored")


@st.cache_data(ttl=600)
def mods(n, r, mode):
    s = C.load_snap(n)
    mm = C.snap_models(s, r, mode)
    return mm, C.blend_daily(mm, s["start"])


@st.cache_data(ttl=86400)
def norm(r, mode):
    return C.fetch_norm(r, mode=mode)


@st.cache_data(ttl=3600)
def ev(r):
    return C.fetch_events(r)


def nvals(nm, idx, which=0):
    if not nm:
        return np.full(len(idx), np.nan)
    return np.array([nm.get(d[5:], [np.nan] * 4)[(0 if hdd else 1) + 2 * which] for d in idx], float)


mm, bd = mods(cur, reg, mode)
if not mm:
    st.info(f"No {C.MODES[mode].lower()} snapshots saved yet. The next model-snapshot run creates them (switch weighting above to keep browsing).")
    st.stop()
nm = norm(reg, mode)
t1, t2, t3, t4, t5, t6 = st.tabs(["Horizons", "Evolution", "Anomaly map", "Season", "Risk map", "Brief"])

# ---- short vs long term
with t1:
    H = [("Short D1-7", 0, 7), ("Medium D8-15", 7, 15), ("Extended D16-35", 15, 35), ("Long D36-46", 35, 46)]
    series = {"Blend": bd[col], **{LAB[k]: v[0][col] for k, v in mm.items()}}
    rows = []
    for name, s in series.items():
        r = {"Model": name}
        for lbl, a, b in H:
            x = s.iloc[a:b]
            r[lbl] = x.mean() if len(x) >= (b - a) / 2 else np.nan
        rows.append(r)
    g = pd.DataFrame(rows).set_index("Model")
    cols = st.columns(4)
    for c, (lbl, a, b) in zip(cols, H):
        x = bd[col].iloc[a:b]
        if len(x):
            nv = np.nanmean(nvals(nm, x.index))
            c.metric(lbl, f"{x.mean():.1f}/day", None if np.isnan(nv) else f"{x.mean() - nv:+.1f} vs 30Y", delta_color="off")
    sp = g.drop(index="Blend").agg(["max", "min"])
    g.loc["Spread (max-min)"] = sp.loc["max"] - sp.loc["min"]
    g.loc["Models reporting"] = g.drop(index=["Blend", "Spread (max-min)"]).notna().sum()
    st.subheader(f"{reg}: average {m} per day by horizon")
    st.dataframe(g.style.format("{:.1f}", na_rep="·"), use_container_width=True)
    fig = go.Figure()
    for name in [i for i in g.index if i not in ("Spread (max-min)", "Models reporting")]:
        fig.add_bar(x=[h[0] for h in H], y=g.loc[name].values, name=name, marker_line_width=2 if name == "Blend" else 0)
    fig.update_layout(barmode="group", height=320, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.25))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("A wide spread in a horizon means the models disagree there; the blend is least reliable. Short = ENS/AIFS/GEFS/GEPS/ICON/UKMO, long = EC 46d only.")

# ---- forecast evolution across model runs
with t2:
    wins = [(bd.index[i], bd.index[i + 6]) for i in range(0, max(0, len(bd) - 6), 7)]
    k = st.selectbox("Target week", range(len(wins)), index=min(1, len(wins) - 1), format_func=lambda i: f"{wins[i][0][5:]} to {wins[i][1][5:]}")
    target = list(bd.index[k * 7:k * 7 + 7])
    lb = st.segmented_control("Run history", ["7d", "14d", "30d", "60d", "All"], default="30d", key="lb") or "30d"
    lim = {"7d": 32, "14d": 60, "30d": 124, "60d": 244, "All": 1500}[lb]

    @st.cache_data(ttl=900, show_spinner="Loading run history…")
    def hist(r, n, md):
        return R.run_store(r, n, md)

    fig, any_ = go.Figure(), False
    for mk, rn in hist(reg, lim, mode).items():
        pts = [(init, d.loc[target, col].sum()) for init, (d, _) in rn.items() if all(t in d.index for t in target)]
        if pts:
            any_ = True
            fig.add_scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name=LAB[mk], mode="lines+markers")
    if nm:
        fig.add_hline(y=float(np.nansum(nvals(nm, target))), line_dash="dot", line_color="#facc15", annotation_text="30Y normal")
    fig.update_layout(height=380, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.25), yaxis_title=f"{m} (week total)", xaxis_title="Model run (UTC init time)", hovermode="x unified")
    fig.update_xaxes(tickformat="%b %d\n%HZ", rangeslider=dict(visible=True, thickness=.06))
    if any_:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No saved runs cover that whole week yet.")
    st.caption("Each point is one distinct model run (by initialisation time) and its forecast for the same target dates. Unchanged data isn't counted as a new run.")

# ---- regional anomaly map
with t3:
    which = st.segmented_control("Normal", ["30Y", "10Y"], default="30Y", label_visibility="collapsed") or "30Y"
    z, miss = {}, []
    for r in regs:
        n_ = norm(r, mode)
        if not n_:
            miss.append(r)
            continue
        s = mods(cur, r, mode)[1][col]
        s = s[s.index >= T.isoformat()].iloc[:35]
        z[r] = pd.Series(s.values - nvals(n_, s.index, 0 if which == "30Y" else 1), index=s.index)
    if z:
        zz = pd.DataFrame(z).T.sort_index(axis=1)
        xs = list(zz.columns)
        cs = [[0, "#fb923c"], [.5, "#0f172a"], [1, "#38bdf8"]] if hdd else [[0, "#38bdf8"], [.5, "#0f172a"], [1, "#ef4444"]]
        fig = go.Figure(go.Heatmap(z=zz.values, x=pd.to_datetime(xs), y=list(zz.index), colorscale=cs, zmid=0, colorbar=dict(title="DD/day"),
                                   hovertemplate="%{y} %{x|%a %b %d}<br>%{z:+.1f} DD/day<extra></extra>"))
        fig.update_layout(height=360, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0))
        fig.update_xaxes(tickformat="%b %d", dtick=3 * 86400000, tickangle=-45, showgrid=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Daily {m} minus the {which} normal for the next 35 days. " + ("Blue = colder than normal." if hdd else "Red = hotter than normal."))
    if miss:
        st.caption("Normals not saved yet for: " + ", ".join(miss))

# ---- season trajectory
with t4:
    y0 = T.year if T.month >= 10 else T.year - 1
    s0 = dt.date(y0, 10, 1) if hdd else (dt.date(T.year, 5, 1) if T.month >= 5 else dt.date(T.year - 1, 5, 1))

    @st.cache_data(ttl=10800, show_spinner="Loading season-to-date weather…")
    def actual(r, s_iso, md):
        pts = C.pts(r)
        w = C.wvec(r, md)

        def dser(raw):
            arr = raw if isinstance(raw, list) else [raw]
            X = np.array([[np.nan if v is None else v for v in it["daily"]["temperature_2m_mean"]] for it in arr], float)[:, None, :]
            _, h, c = C.weigh(X, w)
            return pd.DataFrame({"hdd": h[0], "cdd": c[0]}, index=arr[0]["daily"]["time"])
        base = dict(C._loc(pts), daily="temperature_2m_mean", temperature_unit="fahrenheit", timezone=C.TZ)
        a = dser(C.get(C.ARCH, dict(base, start_date=s_iso, end_date=(T - dt.timedelta(days=6)).isoformat())))
        b = dser(C.get(C.FCST, dict(base, past_days=7, forecast_days=1)))
        s = pd.concat([a, b])
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s[s.index < T.isoformat()]

    try:
        dd = actual(reg, s0.isoformat(), mode)[col]
        fcs = bd[col][bd.index >= T.isoformat()]
        allx = list(dd.index) + list(fcs.index)
        cum_a = dd.cumsum()
        cum_f = pd.Series(cum_a.iloc[-1] + fcs.cumsum().values, index=fcs.index)
        fig = go.Figure()
        fig.add_scatter(x=cum_a.index, y=cum_a.values, name="Actual", line=dict(color="#38bdf8" if hdd else "#fb923c", width=3))
        fig.add_scatter(x=cum_f.index, y=cum_f.values, name="Forecast (blend)", line=dict(color="white", dash="dash", width=3))
        for i, (lb, cl) in enumerate((("30Y normal", "#facc15"), ("10Y normal", "#a3e635"))):
            if nm:
                nc = np.nan_to_num(nvals(nm, allx, i)).cumsum()
                fig.add_scatter(x=allx, y=nc, name=lb, line=dict(color=cl, dash="dot"))
        fig.update_layout(height=360, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.25), yaxis_title=f"Cumulative {m}")
        st.plotly_chart(fig, use_container_width=True)
        if nm:
            n30 = np.nan_to_num(nvals(nm, allx, 0)).cumsum()
            k1 = st.columns(2)
            k1[0].metric(f"Season to date ({s0:%b %d})", f"{cum_a.iloc[-1]:.0f}", f"{cum_a.iloc[-1] - n30[len(dd) - 1]:+.0f} vs 30Y", delta_color="off")
            if len(cum_f):
                k1[1].metric(f"Projected by {cum_f.index[-1][5:]}", f"{cum_f.iloc[-1]:.0f}", f"{cum_f.iloc[-1] - n30[-1]:+.0f} vs 30Y", delta_color="off")
    except Exception as e:
        st.error(f"Season data unavailable: {e}")

# ---- event risk map
with t5:
    z, txt, alerts = {}, {}, []
    for r in regs:
        try:
            fx, al = ev(r)
        except Exception:
            continue
        sc = ((fx.snow >= 3) * 1 + (fx.snow >= 8) * 2 + (fx.lo <= 15) * 1 + (fx.lo <= 5) * 2 + (fx.hi >= 95) * 1 + (fx.hi >= 100) * 2 + (fx.gust >= 45) * 1 + (fx.rain >= 2) * 1).values
        z[r] = sc
        lab = C.flag_days(fx).set_index("Date")["Risk"].to_dict()
        txt[r] = [lab.get(d[5:], "") for d in fx.date]
        xs = list(fx.date)
        alerts.append({"Region": r, "NWS alert types": len(al), "Top alert": al[0]["Event"] if al else ""})
    if z:
        zz = pd.DataFrame(z).T
        fig = go.Figure(go.Heatmap(z=zz.values, x=pd.to_datetime(xs), y=list(zz.index), text=pd.DataFrame(txt).T.values, hovertemplate="%{y} %{x|%a %b %d}<br>%{text}<extra></extra>",
                                   colorscale=[[0, "#10192b"], [.2, "#facc15"], [.5, "#f97316"], [1, "#ef4444"]], zmin=0, zmax=6, showscale=False))
        fig.update_layout(height=340, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0))
        fig.update_xaxes(tickformat="%b %d", dtick=2 * 86400000, tickangle=-45, showgrid=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pd.DataFrame(alerts), hide_index=True, use_container_width=True)
        st.caption("Darker = more risk factors that day (snow, cold, heat, wind, heavy rain). Tap a cell for the details. Source: Open-Meteo 16-day + NWS.")

# ---- brief (run vs run, same cycle 24h earlier)
with t6:
    @st.cache_data(ttl=600)
    def allstore(md):
        return R.run_store_multi(regs, mode=md)

    store = allstore(mode)
    out, shifts = [], []
    for r in regs:
        cr, pr, _ = R.pair(r, 24, store.get(r, {}))
        if not cr:
            continue
        b = C.blend_daily({k: (v, {}) for k, v in cr.items()}, T.isoformat())
        p = C.blend_daily({k: (v, {}) for k, v in pr.items()}, T.isoformat()) if pr else None
        d12, d35 = [x for x in b.index if T.isoformat() <= x][:14], [x for x in b.index if T.isoformat() <= x][14:35]
        n_ = norm(r, mode)
        a12, a35 = b.loc[d12, col].sum(), b.loc[d35, col].sum()
        r12, r35 = R.rev_strict(b, p, d12, col), R.rev_strict(b, p, d35, col)
        an = a12 - np.nansum(nvals(n_, d12)) if n_ else None
        f = lambda v, s="{:+.1f}": "n/a" if v is None else s.format(v)
        out.append(f"{r:<10} Wk1-2 {a12:5.0f} ({f(r12)}) | Wk3-5 {a35:5.0f} ({f(r35)}) | vs30Y Wk1-2 {f(an, '{:+.0f}')}")
        if r12 is not None:
            shifts.append((abs(r12), r, r12))
    head = f"DEGREE-DAY BRIEF ({m}) | latest model runs vs same cycle 24h earlier, same valid dates"
    tail = ["", "Biggest Wk1-2 shifts: " + ", ".join(f"{r} {v:+.1f}" for _, r, v in sorted(shifts, reverse=True)[:3])] if shifts else []
    st.code("\n".join([head, ""] + out + tail), language=None)
    st.caption("Tap the copy icon on the box to paste the brief into a message or email. n/a = the 24h-earlier run isn't saved yet.")
