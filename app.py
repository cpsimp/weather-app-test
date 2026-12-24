import datetime as dt, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, runs as R, ui, trader as TR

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

# ---------------- desk strip (all regions, from saved runs)
@st.cache_data(ttl=600, show_spinner=False)
def all_store(md):
    return R.run_store_multi(regs, mode=md)


with st.expander("Desk strip: all regions, next 14 days", expanded=True):
    dk1, dk2 = st.columns([1, 2])
    dmet = dk1.radio("Strip metric", ["HDD", "CDD"], index=0 if START.month in (10, 11, 12, 1, 2, 3, 4) else 1, horizontal=True, key="dmet")
    dhrs = dl[cmp] or 24
    dk2.caption(f"Latest run vs the run {dhrs}h earlier, same dates. Models columns count how many moved by more than 3 degree-days.")
    try:
        dsk = TR.desk(regs, all_store(mode), mode, START, dmet.lower(), dhrs, lambda r: norms(r, mode))
    except Exception as e:
        dsk = None
        st.caption(f"Desk strip unavailable: {str(e)[:80]}")
    if dsk is not None and len(dsk):
        fm = {c: "{:+.0f}" for c in dsk.columns if c.startswith("vs") or c.startswith("Δ")} | {"Next 14d": "{:.0f}"}
        st.dataframe(dsk.style.format(fm, na_rep="n/a"), hide_index=True, use_container_width=True)
        mv = dsk.dropna(subset=[c for c in dsk.columns if c.startswith("Δ")]).copy()
        if len(mv):
            c0 = [c for c in mv.columns if c.startswith("Δ")][0]
            top = mv.loc[mv[c0].abs().idxmax()]
            st.markdown(f"**Biggest mover:** {top['Region']}: {top['Read']}")
    elif dsk is not None:
        st.caption("No saved runs for this weighting yet.")

tab_m, tab_t, tab_e, tab_i = st.tabs(["Models", "Trader", "Events", "Indices"])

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


# ---------------- trader tools
with tab_t:
    bdl = C.blend_daily(models, START)
    colm = m  # 'hdd' or 'cdd'

    @st.cache_data(ttl=3600, show_spinner="Loading season-to-date actuals…")
    def actual(r, s_iso, md):
        return C.actual_dd(r, s_iso, md, START)

    @st.cache_data(ttl=3600, show_spinner="Loading ensemble members…")
    def members_(r, md, start_iso):
        return TR.ens_members(r, ["ecens", "aifs", "gefs", "geps"], md, dt.date.fromisoformat(start_iso))

    @st.cache_data(ttl=3600, show_spinner="Loading daily highs and lows…")
    def extremes_(r, md, start_iso):
        out = {}
        for mk in ("ecens", "gefs"):
            try:
                out[mk] = TR.fetch_extremes(r, mk, dt.date.fromisoformat(start_iso), md)
            except Exception:
                pass
        return out

    @st.cache_data(ttl=3600, show_spinner="Loading basin forecasts…")
    def basins_():
        return TR.fetch_basins()

    st.subheader(f"{reg}: {M} by EIA storage week and month")
    per = TR.periods(START)
    try:
        act = actual(reg, TR.earliest_start(per).isoformat(), mode) if TR.earliest_start(per) < START else None
    except Exception as e:
        act = None
        st.caption(f"Observed days unavailable ({str(e)[:60]}); totals use forecast days only.")
    pf = TR.period_frame(per, bdl, act, nm, START, colm)
    if len(pf):
        fm = {c: "{:.0f}" for c in ("Observed", "Forecast", "Total", "Normal 30Y", "Normal 10Y")} | {c: "{:+.0f}" for c in ("vs 30Y", "vs 10Y")}
        st.dataframe(pf.style.format({k: v for k, v in fm.items() if k in pf.columns}, na_rep="–"), hide_index=True, use_container_width=True)
        st.caption("Storage weeks run Saturday to Friday and the EIA report comes the following Thursday. Months are observed days so far plus the blended forecast; "
                   "'Days' shows how many days are covered (later periods may be partial because the models run out). vs-normal compares only the covered days.")

    st.subheader("Odds of exceeding a number")
    E = members_(reg, mode, START.isoformat())
    spans = {"Days 1-7": (0, 7), "Days 8-14": (7, 14), "Days 1-14": (0, 14), "Days 15-21": (14, 21), "Days 22-28": (21, 28), "Days 1-28": (0, 28)}
    c1, c2 = st.columns(2)
    sp = c1.selectbox("Period", list(spans), index=2)
    a_, b_ = spans[sp]
    vals, wts, used = TR.pooled(E, a_, b_, colm) if E else (None, None, [])
    if vals is None:
        st.info("No ensemble covers that whole period (or data is unavailable right now).")
    else:
        lo, md_, hi = (TR.wpct(vals, wts, q) for q in (10, 50, 90))
        thr = c2.number_input(f"Threshold ({M} total)", value=float(round(md_)), step=5.0)
        k = st.columns(4)
        k[0].metric("P(above threshold)", f"{TR.exceed(vals, wts, thr):.0f}%")
        k[1].metric("P10", f"{lo:.0f}")
        k[2].metric("Median", f"{md_:.0f}")
        k[3].metric("P90", f"{hi:.0f}")
        fg = go.Figure(go.Histogram(x=vals, nbinsx=24, histnorm="probability", marker_color="#38bdf8" if hdd else "#fb923c"))
        fg.add_vline(x=thr, line_color="white", line_dash="dash")
        if nm:
            idx = (0 if hdd else 1)
            nv = [nm[(START + dt.timedelta(days=j)).isoformat()[5:]][idx] for j in range(a_, b_) if (START + dt.timedelta(days=j)).isoformat()[5:] in nm]
            fg.add_vline(x=sum(nv), line_color="#facc15", line_dash="dot", annotation_text="30Y normal")
        fg.update_layout(height=260, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), xaxis_title=f"{M} total, {sp}", yaxis_title="share of members", bargap=.05)
        st.plotly_chart(fg, use_container_width=True)
        st.caption("Built from every ensemble member of " + ", ".join(C.MODELS[u][0] for u in used) + " covering the whole period, each model weighted equally. "
                   "Treat it as the models' own odds, not a calibrated probability.")

    st.subheader("Peak-load temperatures: daily lows and highs")
    X = extremes_(reg, mode, START.isoformat())
    if X:
        hot = not hdd
        ef = TR.extremes_frame(X, hot)
        if len(ef):
            fx2 = go.Figure()
            xs = pd.to_datetime(ef.date)
            fx2.add_scatter(x=xs, y=ef.p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
            fx2.add_scatter(x=xs, y=ef.p10, line=dict(width=0), fill="tonexty", fillcolor="rgba(148,163,184,.25)", name="P10-P90")
            fx2.add_scatter(x=xs, y=ef["mean"], name="Mean", line=dict(color="white", width=3))
            fx2.add_scatter(x=xs, y=ef.extreme, name="Coldest member" if not hot else "Hottest member", line=dict(color="#38bdf8" if not hot else "#ef4444", dash="dot"))
            fx2.add_hline(y=32 if not hot else 95, line_color="#facc15", line_dash="dash")
            fx2.update_layout(height=320, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.25),
                              yaxis_title="°F (weighted across the region's cities)", hovermode="x unified")
            fx2.update_xaxes(tickformat="%a %b %d", dtick=2 * 86400000, tickangle=-45)
            st.plotly_chart(fx2, use_container_width=True)
            i0 = ef["extreme"].idxmax() if hot else ef["extreme"].idxmin()
            st.caption(("Daily HIGHS" if hot else "Daily LOWS") + f", EC ENS + GEFS members pooled. Most extreme single member: {ef.at[i0, 'extreme']:.0f}°F on {ef.at[i0, 'date']}. "
                       "Morning lows drive winter peak load and afternoon highs drive summer peak. Dashed line = " + ("95°F" if hot else "32°F") + ".")
    else:
        st.caption("Daily high/low members unavailable right now.")

    st.subheader("Gas production freeze-off watch (next 16 days)")
    try:
        bt, lows, snow, gust = basins_()
        names = list(TR.BASINS)
        with st.expander("Freeze thresholds by basin (my default estimates, editable)"):
            ed = st.data_editor(TR.basin_defaults(), hide_index=True, use_container_width=True, disabled=["Basin", "Confidence"], key="frz_tbl")
            st.caption("Onset = forecast low where freeze-offs typically start; severe = where losses typically get large. Only the Permian range is directly from published analysis "
                       "(SynMax: Midland lows of 20-35F, accelerating below 20F). The others are my estimates calibrated to Uri (2021), Elliott (2022) and Heather (2024), "
                       "and Bcf/d are rough 2025 figures. Duration, wind, ice and power outages matter as much as the number, so use this to prioritise, not to size a position.")
        on, sev, bc = (ed[c].astype(float).values for c in ("Onset low °F", "Severe low °F", "Bcf/d (approx)"))
        hm = go.Figure(go.Heatmap(z=lows - on[:, None], x=pd.to_datetime(bt), y=names, customdata=lows, zmin=-25, zmax=25,
                                  colorscale=[[0, "#7c3aed"], [.4, "#38bdf8"], [.5, "#1e293b"], [1, "#fb923c"]],
                                  hovertemplate="%{y} %{x|%a %b %d}<br>low %{customdata:.0f}°F (%{z:+.0f} vs onset)<extra></extra>", colorbar=dict(title="Low vs onset °F")))
        hm.update_layout(height=300, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0))
        hm.update_xaxes(tickformat="%b %d", dtick=2 * 86400000, tickangle=-45)
        st.plotly_chart(hm, use_container_width=True)
        e_on, e_sev = TR.exposed(lows, on, bc), TR.exposed(lows, sev, bc)
        p1, p2 = int(np.nanargmax(e_on)), int(np.nanargmax(e_sev))
        k = st.columns(4)
        k[0].metric("Peak production at/below onset", f"{e_on[p1]:.0f} Bcf/d", f"{bt[p1][5:]}", delta_color="off")
        k[1].metric("Peak at/below severe", f"{e_sev[p2]:.0f} Bcf/d", f"{bt[p2][5:]}" if e_sev[p2] > 0 else "none", delta_color="off")
        k[2].metric("Days any basin at onset", f"{int((e_on > 0).sum())}")
        k[3].metric("Share of ~105 Bcf/d at peak", f"{e_on[p1] / bc.sum() * 100:.0f}%")
        fb = go.Figure()
        fb.add_bar(x=pd.to_datetime(bt), y=e_on, name="At/below onset", marker_color="#38bdf8")
        fb.add_bar(x=pd.to_datetime(bt), y=e_sev, name="At/below severe", marker_color="#7c3aed")
        fb.update_layout(barmode="overlay", height=230, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Bcf/d exposed", legend=dict(orientation="h", y=-.3))
        fb.update_xaxes(tickformat="%b %d", dtick=2 * 86400000, tickangle=-45)
        st.plotly_chart(fb, use_container_width=True)
        bs = TR.basin_summary(bt, lows, on, sev, bc, names)
        st.dataframe(bs.style.format({"Bcf/d": "{:.1f}", "Onset °F": "{:.0f}", "Severe °F": "{:.0f}", "Coldest low": "{:.0f}"}), hide_index=True, use_container_width=True)
        st.caption("Exposed = production in basins whose forecast low is at or below that basin's threshold that day. A deterministic forecast at one point per basin; "
                   "several days in a row at or below onset (see Longest run) is what usually produces real losses.")
    except Exception as e:
        st.caption(f"Basin forecast unavailable: {str(e)[:80]}")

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
