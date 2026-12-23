import datetime as dt, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, runs as R, ui

st.set_page_config(page_title="Degree-Day Desk", page_icon="🌡️", layout="wide")
ui.theme()
START = C.today_est()


@st.cache_data(ttl=10800, show_spinner="Loading models…")
def load(reg, start_iso):
    start, res, errs = dt.date.fromisoformat(start_iso), {}, []
    with ThreadPoolExecutor(3) as ex:
        futs = {mk: ex.submit(C.fetch_model_modes, reg, mk, start) for mk in C.MODELS}
    for mk, f in futs.items():
        try:
            res[mk] = f.result()
        except Exception as e:
            errs.append(f"{C.MODELS[mk][0]}: {str(e)[:70]}")
    return res, errs, dt.datetime.now(C.ZoneInfo(C.TZ)).strftime("%H:%M ET")


@st.cache_data(ttl=3600)
def events(reg):
    return C.fetch_events(reg)


@st.cache_data(ttl=3600)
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


@st.cache_data(ttl=86400)
def norms(reg, mode):
    try:
        return C.fetch_norm(reg, mode=mode)
    except Exception:
        return None


# ---------------- sidebar
qp, regs = st.query_params, list(C.REG)
reg = st.sidebar.selectbox("Region", regs, index=regs.index(qp["reg"]) if qp.get("reg") in regs else 0)
mods = ["blend"] + list(C.MODELS)
sel = st.sidebar.selectbox("Model", mods, index=mods.index(qp["mod"]) if qp.get("mod") in mods else 0, format_func=lambda k: "Blend" if k == "blend" else C.MODELS[k][0])
m = st.sidebar.radio("Metric", ["hdd", "cdd"], index=0 if qp.get("met", "hdd") == "hdd" else 1, horizontal=True, format_func=str.upper)
st.query_params.update(reg=reg, mod=sel, met=m)
M, hdd = m.upper(), m == "hdd"
dl = {"6h": 6, "12h (00Z vs 12Z)": 12, "24h (same cycle)": 24, "None": 0}
cmp = st.sidebar.selectbox("Compare latest run with the run from", list(dl), index=2)
st.sidebar.caption("Each model is compared with its own run from exactly that long before, on the same valid dates.")
if st.sidebar.button("Refresh all data"):
    st.cache_data.clear()
    st.rerun()

st.title("Degree-Day Desk")
mode = ui.weighting()
try:
    al = json.loads((C.DATA / "alerts.json").read_text())
    for a in al.get("alerts", []):
        st.warning(f"**{a['region']}** Wk1-2 {a['metric']} {a['rev']:+.1f} deg-days vs prior snapshot ({al['run'][:16]}Z)")
except Exception:
    pass

tab_m, tab_e, tab_i = st.tabs(["Models", "Events", "Indices"])

# ---------------- models
with tab_m:
    allm, errs, asof = load(reg, START.isoformat())
    models = {mk: v[mode] for mk, v in allm.items()}
    for e in errs:
        st.warning(e)
    if not models or (sel != "blend" and sel not in models):
        st.error("No data for this selection yet. Try Refresh or another model.")
        st.stop()
    cd, cw = (C.blend_daily(models, START), C.blend_weeks(models)) if sel == "blend" else models[sel]
    prev, pm, cur_f = None, {}, {}
    if cmp != "None":
        cur_r, prv_r, rinfo = R.pair(reg, dl[cmp], mode=mode)
        cur_f = {k: (v, {}) for k, v in cur_r.items()}
        pm = {k: (v, {}) for k, v in prv_r.items()}
        cur_s = C.blend_daily(cur_f, START) if sel == "blend" else (cur_f[sel][0] if sel in cur_f else None)
        prev = C.blend_daily(pm, START) if sel == "blend" else (pm[sel][0] if sel in pm else None)
        with st.expander("Which runs are compared"):
            st.dataframe(pd.DataFrame([{"Model": C.MODELS[k][0], "Latest run": f"{v[0]:%b %d %HZ}", "Compared with": f"{v[1]:%b %d %HZ}" if v[1] else "–", "Match": v[2] or "none yet", "Cycle source": v[3]} for k, v in rinfo.items()]), hide_index=True, use_container_width=True)
    nm = norms(reg, mode)
    st.caption(f"{reg} · {C.MODES[mode]} · {'Blend' if sel == 'blend' else C.MODELS[sel][0]} · data {asof} · compare: {cmp}")

    rows, p1, p9, tl = [], ("h10" if hdd else "c10"), ("h90" if hdd else "c90"), ("cold" if hdd else "hot")
    for w in range(1, 7):
        x = cw.get(w)
        if not x:
            continue
        v = x[m]
        rows.append({"Week": w, "Dates": f"{x['dates'][0][5:]}–{x['dates'][-1][5:]}", M: v,
                     "Δ run": R.rev_strict(cur_s, prev, x["dates"], m) if prev is not None else None,
                     "Δ 30Y": C.vs_norm(v, nm, x["dates"], m, "30"), "Δ 10Y": C.vs_norm(v, nm, x["dates"], m, "10"),
                     "P10": x[p1], "P90": x[p9], "Tail %": x[tl]})
    wk = pd.DataFrame(rows)
    tot = lambda col, ws: (wk.loc[wk.Week.isin(ws), col].sum(min_count=1) if len(wk) else None)
    k = st.columns(4)
    for c, (lbl, ws) in zip(k[:2], [("Wk 1-2", [1, 2]), ("Wk 1-5", [1, 2, 3, 4, 5])]):
        v, r = tot(M, ws), tot("Δ run", ws)
        c.metric(f"{lbl} {M}", "–" if pd.isna(v) else f"{v:.1f}", None if pd.isna(r) else f"{r:+.1f} vs run", delta_color="off")
    for c, (lbl, col) in zip(k[2:], [("vs 30Y norm (Wk 1-5)", "Δ 30Y"), ("vs 10Y norm (Wk 1-5)", "Δ 10Y")]):
        v = tot(col, [1, 2, 3, 4, 5])
        c.metric(lbl, "–" if pd.isna(v) else f"{v:+.1f}", delta_color="off")

    fig = go.Figure()
    fig.add_bar(x=cd.index, y=cd[m], name="Now", marker_color="#38bdf8" if hdd else "#fb923c")
    if prev is not None:
        pv = prev.reindex(cd.index)
        fig.add_scatter(x=pv.index, y=pv[m], name="Prior run", line=dict(color="white", dash="dash"))
    if nm:
        for i, (nmx, col) in enumerate([("30Y", "#facc15"), ("10Y", "#a3e635")]):
            ys = [nm.get(d[5:], [None] * 4)[(0 if hdd else 1) + 2 * i] for d in cd.index]
            fig.add_scatter(x=cd.index, y=ys, name=nmx + " norm", line=dict(color=col, dash="dot"))
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"), template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Weekly {M}")
    st.dataframe(wk.style.format({c: "{:+.1f}" for c in ["Δ run", "Δ 30Y", "Δ 10Y"]} | {M: "{:.1f}", "P10": "{:.0f}", "P90": "{:.0f}", "Tail %": "{:.0f}"}, na_rep="–"), hide_index=True, use_container_width=True)

    st.subheader(f"Models by week ({M}); blue = colder than blend, orange = milder")
    bl, grid = C.blend_weeks(models), []
    for mk, (d, wks) in {"blend": (None, C.blend_weeks(models)), **models}.items():
        w_ = wks if d is None else wks
        r = {"Model": "Blend" if mk == "blend" else C.MODELS[mk][0]} | {f"W{w}": (w_[w][m] if w in w_ else None) for w in range(1, 7)}
        if mk != "blend" and mk in pm and mk in cur_f:
            rv = [R.rev_strict(cur_f[mk][0], pm[mk][0], w_[w]["dates"], m) for w in range(1, 6) if w in w_]
            rv = [x for x in rv if x is not None]
            r["Δ run Wk1-5"] = sum(rv) if rv else None
        grid.append(r)
    gdf = pd.DataFrame(grid)
    wc = [f"W{w}" for w in range(1, 7)]
    def paint(col):
        out = []
        for i, v in enumerate(col):
            b = gdf.iloc[0][col.name]
            s = 0 if pd.isna(v) or pd.isna(b) else (v - b) * (1 if hdd else -1)
            out.append("color:#38bdf8" if s > 0.5 else "color:#fb923c" if s < -0.5 else "")
        return out
    st.dataframe(gdf.style.apply(paint, subset=wc).format("{:.1f}", subset=wc + (["Δ run Wk1-5"] if "Δ run Wk1-5" in gdf else []), na_rep="–"), hide_index=True, use_container_width=True)

    with st.expander("Load impact (set your own sensitivities)"):
        c1, c2 = st.columns(2)
        gh = c1.number_input("GW per HDD (Bcf/d for ConUS Gas)", 0.0, step=0.1, key=f"gh_{reg}")
        gc = c2.number_input("GW per CDD", 0.0, step=0.1, key=f"gc_{reg}")
        g = gh if hdd else gc
        r12, r15 = tot("Δ run", [1, 2]), tot("Δ run", [1, 2, 3, 4, 5])
        if g and not pd.isna(r12):
            st.metric("Avg daily load change vs prior run", f"{r12 / 14 * g:+.2f} (Wk 1-2)", f"{r15 / 35 * g:+.2f} (Wk 1-5)" if not pd.isna(r15) else None, delta_color="off")
        else:
            st.caption("Enter GW per degree-day and pick a comparison.")

# ---------------- events
with tab_e:
    fx, al_ = events(reg)
    st.subheader(f"{reg}: active NWS alerts")
    if al_:
        st.dataframe(pd.DataFrame(al_), hide_index=True, use_container_width=True)
    else:
        st.info("No active warnings of interest.")
    st.subheader("16-day model risk days (worst city in region)")
    fl = C.flag_days(fx)
    if len(fl):
        st.dataframe(fl, hide_index=True, use_container_width=True)
    else:
        st.info("None flagged.")
    st.caption("Flags: snow ≥3 in, low ≤15F, high ≥95F, gust ≥45 mph, rain ≥2 in. Source: Open-Meteo, NWS.")
    ov = []
    for r in regs:
        try:
            f, a = events(r)
            ov.append({"Region": r, "Risk days": len(C.flag_days(f)), "NWS alert types": len(a)})
        except Exception:
            ov.append({"Region": r, "Risk days": None, "NWS alert types": None})
    st.subheader("All regions")
    st.dataframe(pd.DataFrame(ov), hide_index=True, use_container_width=True)

# ---------------- indices
with tab_i:
    ix, oni, ierr = indices()
    for e in ierr:
        st.warning("Index fetch failed: " + e)
    east = {"PNA": 1, "NAO": -1, "AO": -1}
    for name, s in ix.items():
        obs, fc = s[s.index <= START.isoformat()], s[s.index > START.isoformat()]
        f7, f15 = fc.iloc[:7].mean(), fc.iloc[7:15].mean()
        lab = lambda v: "n/a" if pd.isna(v) else f"{v:+.2f} " + ("colder East" if v * east[name] > .3 else "milder East" if v * east[name] < -.3 else "neutral")
        c = st.columns(3)
        c[0].metric(name + " (latest obs)", f"{obs.iloc[-1]:+.2f}" if len(obs) else "–")
        c[1].metric("GFS days 1-7", lab(f7)); c[2].metric("GFS days 8-15", lab(f15))
        fg = go.Figure()
        fg.add_scatter(x=obs.index, y=obs.values, name="obs", line=dict(color="#38bdf8"))
        fg.add_scatter(x=pd.concat([obs.iloc[-1:], fc]).index, y=pd.concat([obs.iloc[-1:], fc]).values, name="GFS fcst", line=dict(color="#fb923c", dash="dash"))
        fg.add_hline(y=0, line_color="#475569")
        fg.update_layout(height=220, margin=dict(l=0, r=0, t=0, b=0), template="plotly_dark", showlegend=False)
        st.plotly_chart(fg, use_container_width=True)
    if oni:
        st.metric(f"ENSO (ONI {oni[0]})", f"{oni[1]:+.1f}", "El Niño" if oni[1] >= .5 else "La Niña" if oni[1] <= -.5 else "Neutral", delta_color="off")
    st.caption("CPC daily teleconnections. East-US read: PNA+ / NAO- / AO- = colder East. MJO and EPO not included.")
