import datetime as dt
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, runs as R, ui, data as D, load as LD

START = C.today_est()
regs = list(C.REG)
st.title("📊 Models")
reg, m, mode = ui.controls()
M, hdd = m.upper(), m == "hdd"
c1, c2 = st.columns(2)
mods = ["blend"] + list(C.MODELS)
sel = c1.selectbox("Model", mods, format_func=lambda k: "Blend" if k == "blend" else C.MODELS[k][0])
dl = {"6h": 6, "12h (00Z vs 12Z)": 12, "24h (same cycle)": 24, "None": 0}
cmp = c2.selectbox("Compare latest run with the run from", list(dl), index=2, help="Each model is compared with its own run from exactly that long before, on the same valid dates.")

msec = st.segmented_control("View", ["Models", "Events", "Indices"], default="Models", key="mod_sec", label_visibility="collapsed") or "Models"

# ---------------- models
if msec == "Models":
    allm, errs, asof = D.models(reg, START.isoformat())
    models = {mk: v[mode] for mk, v in allm.items()}
    for e in errs:
        st.warning(e)
    if not models or (sel != "blend" and sel not in models):
        st.error("No data for this selection yet. Try another model, or check the Status page.")
        st.stop()
    cd, cw = (C.blend_daily(models, START), C.blend_weeks(models)) if sel == "blend" else models[sel]
    prev, pm, cur_f = None, {}, {}
    if cmp != "None":
        cur_r, prv_r, rinfo = R.pair(reg, dl[cmp], mode=mode)
        cur_f = {k: (v, {}) for k, v in cur_r.items()}
        pm = {k: (v, {}) for k, v in prv_r.items()}
        like = C.like_for_like(cur_r, prv_r, START)
        cur_s = like[0] if sel == "blend" else (cur_f[sel][0] if sel in cur_f else None)
        prev = (like[1] if len(like[1]) else None) if sel == "blend" else (pm[sel][0] if sel in pm else None)
        with st.expander("Which runs are compared"):
            st.dataframe(pd.DataFrame([{"Model": C.MODELS[k][0], "Latest run": f"{v[0]:%b %d %HZ}", "Compared with": f"{v[1]:%b %d %HZ}" if v[1] else "–", "Match": v[2] or "none yet", "Cycle source": v[3]} for k, v in rinfo.items()]), hide_index=True, width="stretch")
    nm = D.norm(reg, mode)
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
    st.plotly_chart(fig, width="stretch")

    st.subheader(f"Weekly {M}")
    st.dataframe(wk.style.format({c: "{:+.1f}" for c in ["Δ run", "Δ 30Y", "Δ 10Y"]} | {M: "{:.1f}", "P10": "{:.0f}", "P90": "{:.0f}", "Tail %": "{:.0f}"}, na_rep="–"), hide_index=True, width="stretch")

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
    st.dataframe(gdf.style.apply(paint, subset=wc).format("{:.1f}", subset=wc + (["Δ run Wk1-5"] if "Δ run Wk1-5" in gdf else []), na_rep="–"), hide_index=True, width="stretch")

    fit = D.load_fit()
    auto = LD.has(fit, reg, mode)
    with st.expander("Load impact" if auto else "Load impact (set your own sensitivity)"):
        per = LD.per_degree(fit, reg, mode, cd.iloc[:14], m)
        unit = "Bcf/d" if reg == "ConUS Gas" else "GW"
        if per is not None:
            st.caption(f"Fitted to real load: in the next 14 days' weather, one more {M} on every day adds about **{per:.2f} GW** to average load. It changes with the weather, so leave the box at 0 to use it, or type your own.")
        g = st.number_input(f"Your own {unit} per {M}", 0.0, step=0.1, key=f"g{m[0]}_{reg}") or per
        r12, r15 = tot("Δ run", [1, 2]), tot("Δ run", [1, 2, 3, 4, 5])
        if g and not pd.isna(r12):
            st.metric(f"Avg daily load change vs prior run ({unit})", f"{r12 / 14 * g:+.2f} (Wk 1-2)", f"{r15 / 35 * g:+.2f} (Wk 1-5)" if not pd.isna(r15) else None, delta_color="off")
        else:
            st.caption(f"Pick a comparison above{'' if g else f' and enter {unit} per {M}'} to see the change in load.")


# ---------------- events
if msec == "Events":
    fx, al_ = D.events(reg)
    st.subheader(f"{reg}: active NWS alerts")
    if al_:
        st.dataframe(pd.DataFrame(al_), hide_index=True, width="stretch")
    else:
        st.info("No active warnings of interest.")
    st.subheader("16-day model risk days (worst city in region)")
    fl = C.flag_days(fx)
    if len(fl):
        st.dataframe(fl, hide_index=True, width="stretch")
    else:
        st.info("None flagged.")
    st.caption("Flags: snow ≥3 in, low ≤15F, high ≥95F, gust ≥45 mph, rain ≥2 in. Source: Open-Meteo, NWS.")
    ov = []
    for r in regs:
        try:
            f, a = D.events(r)
            ov.append({"Region": r, "Risk days": len(C.flag_days(f)), "NWS alert types": len(a)})
        except Exception:
            ov.append({"Region": r, "Risk days": None, "NWS alert types": None})
    st.subheader("All regions")
    st.dataframe(pd.DataFrame(ov), hide_index=True, width="stretch")

# ---------------- indices
if msec == "Indices":
    ix, oni, ierr = D.indices()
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
        st.plotly_chart(fg, width="stretch")
    if oni:
        st.metric(f"ENSO (ONI {oni[0]})", f"{oni[1]:+.1f}", "El Niño" if oni[1] >= .5 else "La Niña" if oni[1] <= -.5 else "Neutral", delta_color="off")
    st.caption("CPC daily teleconnections. East-US read: PNA+ / NAO- / AO- = colder East. MJO and EPO not included.")
