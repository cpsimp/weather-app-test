import datetime as dt, json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C

st.set_page_config(page_title="Degree-Day Desk", page_icon="🌡️", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{padding:1rem .8rem 3rem;max-width:1100px}
[data-testid=stSidebar],[data-testid=collapsedControl]{display:none}
[data-testid=stMetric]{background:#10192b;border:1px solid #22324f;border-radius:12px;padding:10px 12px}
[data-testid=stMetricLabel]{font-size:.75rem;color:#8fa3bf}
h1{font-size:1.5rem!important;padding:0}h3{font-size:1.05rem!important}
</style>""", unsafe_allow_html=True)

START = C.today_est()
ts = lambda n: dt.datetime.strptime(n, "%Y-%m-%d_%H%M")


@st.cache_data(ttl=300)
def models_of(name, reg):
    sn = C.load_snap(name)
    mm = C.snap_models(sn, reg)
    return C.blend_daily(mm, sn["start"]), mm


@st.cache_data(ttl=10800, show_spinner="Loading live ensembles…")
def live(reg):
    res = {}
    with ThreadPoolExecutor(3) as ex:
        futs = {k: ex.submit(C.fetch_model, reg, k, START) for k in C.MODELS}
    for k, f in futs.items():
        try: res[k] = f.result()
        except Exception: pass
    return res


@st.cache_data(ttl=3600)
def events(reg): return C.fetch_events(reg)


@st.cache_data(ttl=3600)
def indices():
    out, errs = {}, []
    for k in C.IDX:
        try: out[k] = C.fetch_index(k)
        except Exception as e: errs.append(f"{k}: {str(e)[:60]}")
    try: oni = C.fetch_oni()
    except Exception: oni = None
    return out, oni, errs


@st.cache_data(ttl=86400)
def norms(reg):
    try: return C.fetch_norm(reg)
    except Exception: return None


# ---------- controls (main page, not sidebar)
qp, regs = st.query_params, list(C.REG)
h = st.columns([5, 1])
h[0].title("🌡️ Degree-Day Desk")
if h[1].button("↻", help="Refresh"):
    st.cache_data.clear(); st.rerun()
reg = st.pills("Region", regs, default=qp.get("reg") if qp.get("reg") in regs else regs[0], label_visibility="collapsed") or regs[0]
m = st.segmented_control("Metric", ["HDD", "CDD"], default=qp.get("met") if qp.get("met") in ("HDD", "CDD") else "HDD", label_visibility="collapsed") or "HDD"
st.query_params.update(reg=reg, met=m)
col, hdd = m.lower(), m == "HDD"
tint = lambda v: "" if v is None or pd.isna(v) or abs(v) < .05 else f"color:{'#38bdf8' if (v > 0) == hdd else '#fb923c'};font-weight:600"

snaps = C.list_snaps()
cur_n = snaps[-1] if snaps else None
prev_n, cmp_lbl = None, "None"
if cur_n:
    ct, opts = ts(cur_n), {}
    older = snaps[:-1]
    for lbl, hrs in (("Prev run", 0), ("24h", 24), ("48h", 48), ("7d", 168)):
        if older:
            opts[lbl] = older[-1] if hrs == 0 else min(older, key=lambda s: abs((ts(s) - (ct - dt.timedelta(hours=hrs))).total_seconds()))
    cmp_lbl = st.segmented_control("Compare", list(opts) + ["None"], default="24h" if "24h" in opts else "None", label_visibility="collapsed") or "None"
    prev_n = opts.get(cmp_lbl)
    age = (dt.datetime.utcnow() - ct).total_seconds() / 3600
    st.caption(f"Snapshot {cur_n[:10]} {cur_n[11:13]}:{cur_n[13:]}Z ({age:.0f}h old) · compared with {prev_n or 'nothing'}")
try:
    al = json.loads((C.DATA / "alerts.json").read_text())
    for a in al.get("alerts", []):
        st.warning(f"**{a['region']}** Wk1-2 {a['metric']} {a['rev']:+.1f} deg-days vs prior snapshot")
except Exception:
    pass

t_over, t_det, t_ev, t_ix = st.tabs(["Overview", "Detail", "Events", "Indices"])

# ---------- overview: all regions at a glance
with t_over:
    if not cur_n:
        st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    else:
        rows = []
        for r in regs:
            cb, _ = models_of(cur_n, r)
            if cb.empty: continue
            pb = models_of(prev_n, r)[0] if prev_n else None
            row = {"Region": r}
            for w in range(1, 6):
                s = cb[col].iloc[(w - 1) * 7:w * 7]
                row[f"Wk{w}"] = s.sum() if len(s) == 7 else None
            for lbl, (a, b) in (("Δ Wk1-2", (0, 14)), ("Δ Wk3-5", (14, 35))):
                row[lbl] = C.rev(cb, pb, list(cb.index[a:b]), col) if pb is not None and not pb.empty else None
            rows.append(row)
        df = pd.DataFrame(rows).set_index("Region")
        dc, wc = ["Δ Wk1-2", "Δ Wk3-5"], [f"Wk{w}" for w in range(1, 6)]
        st.subheader(f"All regions: blend {m} by week")
        st.dataframe(df.style.map(tint, subset=dc).format("{:.0f}", subset=wc, na_rep="–").format("{:+.1f}", subset=dc, na_rep="–"), use_container_width=True)
        st.caption("Wk = 7-day degree-day total by lead week. Δ = change vs the compared snapshot. Blue = colder, orange = hotter.")

# ---------- detail: one region, all models
with t_det:
    if not cur_n:
        st.info("No snapshots yet.")
    else:
        cb, mm = models_of(cur_n, reg)
        keys = ["blend"] + list(C.MODELS)
        names = ["Blend"] + [C.MODELS[k][0] for k in C.MODELS]
        sel = keys[names.index(st.pills("Model", names, default="Blend", key="mod") or "Blend")]
        pbd, pmm = (models_of(prev_n, reg) if prev_n else (None, {}))
        cd = cb if sel == "blend" else (mm[sel][0] if sel in mm else pd.DataFrame())
        pv = pbd if sel == "blend" else (pmm[sel][0] if sel in pmm else None)
        if cd.empty:
            st.warning("That model isn't in the latest snapshot for this region.")
        else:
            nm = norms(reg)
            rows = []
            for w in range(1, 7):
                d = list(cd.index[(w - 1) * 7:w * 7])
                if len(d) < 7: continue
                v = cd.loc[d, col].sum()
                rows.append({"Week": f"Wk {w}", "Dates": f"{d[0][5:]}–{d[-1][5:]}", m: v,
                             "Δ run": C.rev(cd, pv, d, col) if pv is not None and not pv.empty else None,
                             "Δ 30Y": C.vs_norm(v, nm, d, col, "30"), "Δ 10Y": C.vs_norm(v, nm, d, col, "10")})
            wk = pd.DataFrame(rows)
            tot = lambda c, a, b: wk[c].iloc[a:b].sum(min_count=1) if len(wk) else None
            f = lambda v, s="{:+.1f}": "–" if v is None or pd.isna(v) else s.format(v)
            k = st.columns(3)
            k[0].metric(f"Wk 1-2 {m}", f(tot(m, 0, 2), "{:.0f}"), f(tot("Δ run", 0, 2)) + " vs run", delta_color="off")
            k[1].metric(f"Wk 3-5 {m}", f(tot(m, 2, 5), "{:.0f}"), f(tot("Δ run", 2, 5)) + " vs run", delta_color="off")
            k[2].metric("Wk 1-5 vs 30Y norm", f(tot("Δ 30Y", 0, 5)), "10Y: " + f(tot("Δ 10Y", 0, 5)), delta_color="off")
            fig = go.Figure()
            fig.add_bar(x=cd.index, y=cd[col], name="Now", marker_color="#38bdf8" if hdd else "#fb923c")
            if pv is not None and not pv.empty:
                fig.add_scatter(x=cd.index, y=pv.reindex(cd.index)[col], name="Prior", line=dict(color="white", dash="dash"))
            if nm:
                for i, (lb, cl) in enumerate((("30Y", "#facc15"), ("10Y", "#a3e635"))):
                    fig.add_scatter(x=cd.index, y=[nm.get(d[5:], [None] * 4)[(0 if hdd else 1) + 2 * i] for d in cd.index], name=lb + " norm", line=dict(color=cl, dash="dot"))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.2), template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("Weekly")
            dcols = ["Δ run", "Δ 30Y", "Δ 10Y"]
            st.dataframe(wk.style.map(tint, subset=dcols).format("{:+.1f}", subset=dcols, na_rep="–").format("{:.0f}", subset=[m]), hide_index=True, use_container_width=True)
        st.subheader("Models side by side")
        grid = []
        for mk in ["blend"] + list(mm):
            d = cb if mk == "blend" else mm[mk][0]
            r = {"Model": "Blend" if mk == "blend" else C.MODELS[mk][0]}
            for w in range(1, 6):
                s = d[col].iloc[(w - 1) * 7:w * 7]
                r[f"W{w}"] = s.sum() if len(s) == 7 else None
            pd_ = pbd if mk == "blend" else (pmm[mk][0] if mk in pmm else None)
            r["Δ Wk1-2"] = C.rev(d, pd_, list(d.index[:14]), col) if pd_ is not None and not pd_.empty and len(d) >= 14 else None
            grid.append(r)
        g = pd.DataFrame(grid)
        wcs = [f"W{w}" for w in range(1, 6)]
        def paint(c):
            return ["" if pd.isna(v) or pd.isna(g.iloc[0][c.name]) else ("color:#38bdf8" if (v - g.iloc[0][c.name]) * (1 if hdd else -1) > 3 else "color:#fb923c" if (v - g.iloc[0][c.name]) * (1 if hdd else -1) < -3 else "") for v in c]
        st.dataframe(g.style.apply(paint, subset=wcs).map(tint, subset=["Δ Wk1-2"]).format("{:.0f}", subset=wcs, na_rep="·").format("{:+.1f}", subset=["Δ Wk1-2"], na_rep="–"), hide_index=True, use_container_width=True)
        st.caption("Blue/orange = colder/milder than the blend by more than 3 degree-days.")
        with st.expander("Ensemble spread (live, P10–P90 and extreme-day odds)"):
            lv = live(reg)
            ws = C.blend_weeks(lv) if sel == "blend" else (lv[sel][1] if sel in lv else {})
            p1, p9, tl = ("h10", "h90", "cold") if hdd else ("c10", "c90", "hot")
            sp = [{"Week": f"Wk {w}", m: x[col], "P10": x[p1], "P90": x[p9], "Tail %": x[tl]} for w, x in ws.items()]
            st.dataframe(pd.DataFrame(sp).style.format("{:.0f}"), hide_index=True, use_container_width=True) if sp else st.info("Live data unavailable.")
            st.caption("Tail % = share of members with any day ≤32F (HDD) or ≥82F (CDD).")

# ---------- events
with t_ev:
    fx, al_ = events(reg)
    st.subheader(f"{reg}: active NWS alerts")
    st.dataframe(pd.DataFrame(al_), hide_index=True, use_container_width=True) if al_ else st.info("No active warnings of interest.")
    st.subheader("16-day risk days")
    fl = C.flag_days(fx)
    st.dataframe(fl, hide_index=True, use_container_width=True) if len(fl) else st.info("None flagged.")
    ov = []
    for r in regs:
        try:
            f_, a_ = events(r)
            ov.append({"Region": r, "Risk days": len(C.flag_days(f_)), "NWS types": len(a_)})
        except Exception:
            ov.append({"Region": r, "Risk days": None, "NWS types": None})
    st.subheader("All regions")
    st.dataframe(pd.DataFrame(ov), hide_index=True, use_container_width=True)
    st.caption("Flags: snow ≥3 in, low ≤15F, high ≥95F, gust ≥45 mph, rain ≥2 in (worst city in region).")

# ---------- indices
with t_ix:
    ix, oni, ierr = indices()
    for e in ierr: st.warning("Index fetch failed: " + e)
    east = {"PNA": 1, "NAO": -1, "AO": -1}
    for name, s in ix.items():
        obs, fc = s[s.index <= START.isoformat()], s[s.index > START.isoformat()]
        lab = lambda v, n=name: "n/a" if pd.isna(v) else f"{v:+.2f} " + ("cold E" if v * east[n] > .3 else "mild E" if v * east[n] < -.3 else "neutral")
        c = st.columns(3)
        c[0].metric(name, f"{obs.iloc[-1]:+.2f}" if len(obs) else "–")
        c[1].metric("Days 1-7", lab(fc.iloc[:7].mean())); c[2].metric("Days 8-15", lab(fc.iloc[7:15].mean()))
        both = pd.concat([obs.iloc[-1:], fc])
        fg = go.Figure()
        fg.add_scatter(x=obs.index, y=obs.values, line=dict(color="#38bdf8"))
        fg.add_scatter(x=both.index, y=both.values, line=dict(color="#fb923c", dash="dash"))
        fg.add_hline(y=0, line_color="#475569")
        fg.update_layout(height=170, margin=dict(l=0, r=0, t=0, b=0), template="plotly_dark", showlegend=False)
        st.plotly_chart(fg, use_container_width=True)
    if oni:
        st.metric(f"ENSO (ONI {oni[0]})", f"{oni[1]:+.1f}", "El Niño" if oni[1] >= .5 else "La Niña" if oni[1] <= -.5 else "Neutral", delta_color="off")
    st.caption("PNA+ / NAO- / AO- = colder East US. MJO and EPO not included.")
