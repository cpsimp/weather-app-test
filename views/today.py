import json, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from ddd import core as C, trader as TR, ui, data as D, pre as PRE, score as SC

T = C.today_est()
Ti = T.isoformat()
st.title("🏠 Today")
st.caption(f"{T:%A %b %d, %Y}")
reg, col, mode = ui.controls()
M = col.upper()
snaps = C.list_snaps()
if not snaps:
    st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    st.stop()
WORD = ("colder", "milder") if col == "hdd" else ("hotter", "cooler")
UPC = "#4c9be8" if col == "hdd" else "#ef553b"
DNC = "#f0a35e" if col == "hdd" else "#6bb8e8"


def nsum(nm, dates, which=30):
    """Sum of normals over these dates (None if no normals)."""
    if not nm:
        return None
    i = (0 if col == "hdd" else 1) + (0 if which == 30 else 2)
    v = [nm[d[5:]][i] for d in dates if d[5:] in nm]
    return sum(v) if len(v) == len(dates) else None


# ---- alerts from the snapshot job
try:
    al = json.loads((C.DATA / "alerts.json").read_text())
    for a in al.get("alerts", []):
        st.warning(f"**{a['region']}** Wk1-2 {a['metric']} {a['rev']:+.1f} degree-days vs prior snapshot ({al['run'][:16]}Z)")
except Exception:
    pass

# ---- selected-region snapshot data
mm, bl = D.snap_models(snaps[-1], reg, mode)
sc = D.score()
skill = False
b1, b2 = st.columns([1, 2])
if sc and sc.get("weights"):
    skill = (b2.segmented_control("Blend weights", ["Standard", "Skill-tuned"], default="Standard", key="td_bw", help="Skill-tuned shifts weight toward the models that have verified best recently (see the Scorecard page).") or "Standard") == "Skill-tuned"
if skill:
    bl = SC.blend_w(mm, D.snap_start(snaps[-1]), sc["weights"][mode][reg])
bl = bl[bl.index >= Ti]
nm = D.norm(reg, mode)
hrs = b1.segmented_control("Compare latest run with the run from", ["12h", "24h"], default="24h", key="td_h") or "24h"
H = int(hrs[:-1])
try:
    dsk = D.desk(mode, col, H)
except Exception as e:
    dsk = None
    st.caption(f"Desk strip unavailable: {str(e)[:80]}")
chg = up_w = dn_w = None
if dsk is not None and len(dsk):
    chg = [c for c in dsk.columns if c.startswith("Δ")][0]
    up_w, dn_w = [c for c in dsk.columns if c.startswith("Models ")][:2]

# ================================================================ headline for the selected region
st.subheader(f"{reg}: {M} outlook")
if len(bl) < 7:
    st.info("Latest snapshot has too few forecast days for this region.")
else:
    d7, d814, d1528 = list(bl.index[:7]), list(bl.index[7:14]), list(bl.index[14:28])
    row = dsk[dsk.Region == reg].iloc[0] if dsk is not None and len(dsk) and (dsk.Region == reg).any() else None

    def versus(ds):
        """'12 HDD (4%) milder than normal' for these days, or None without normals."""
        n_ = nsum(nm, ds)
        if n_ is None:
            return None
        d = float(bl.loc[ds, col].sum()) - n_
        if abs(d) < 0.5:
            return "close to normal"
        return f"{abs(d):.0f} {M}" + (f" ({abs(d) / n_ * 100:.0f}%)" if n_ >= 20 else "") + f" {WORD[0] if d > 0 else WORD[1]} than normal"

    say = [f"{lab} {versus(ds)}" for lab, ds in (("the next 7 days look", d7), ("days 8-14 look", d814)) if len(ds) == 7 and versus(ds)]
    if say:
        txt = f"**{' and '.join(say).capitalize().replace(M.lower(), M)}.**"
        if row is not None and not pd.isna(row[chg]):
            read = row["Read"].replace(f" vs {H}h run", "")
            txt += f" Since the run {H}h earlier: {read[0].lower() + read[1:]}."
        st.markdown(txt)
    gone = [C.MODELS[mk][0] for mk in C.MODELS if mk not in mm]
    if gone:
        st.caption(f"⚠️ {', '.join(gone)} missing from the latest snapshot for {reg}, so the blend leans on the other models.")
    k = st.columns(5)
    for c, lab, ds in ((k[0], "Next 7d", d7), (k[1], "Days 8-14", d814), (k[2], "Days 15-28", d1528)):
        if len(ds) >= (7 if lab != "Days 15-28" else 5):
            tot, n30 = float(bl.loc[ds, col].sum()), nsum(nm, ds)
            c.metric(f"{lab} {M}", f"{tot:.0f}", None if n30 is None else f"{tot - n30:+.0f} vs 30Y", delta_color="off")
        else:
            c.metric(f"{lab} {M}", "n/a")
    if row is not None and not pd.isna(row[chg]):
        k[3].metric(f"Change vs {H}h run", f"{row[chg]:+.0f} DD", WORD[0] if row[chg] > 0 else WORD[1] if row[chg] < 0 else "flat", delta_color="off", delta_arrow="off")
    else:
        k[3].metric(f"Change vs {H}h run", "n/a")
    if row is not None:
        tot = int(row[up_w] + row[dn_w] + row["Flat"])
        k[4].metric("Model consensus", f"{int(row[up_w])} {up_w.split()[1]}" if tot else "n/a", f"{int(row[dn_w])} {dn_w.split()[1]}, {int(row['Flat'])} flat of {tot}" if tot else None, delta_color="off", delta_arrow="off")
    else:
        k[4].metric("Model consensus", "n/a")

    # daily chart with normal
    n_show = min(28, len(bl))
    ds = list(bl.index[:n_show])
    fig = go.Figure()
    nv = [nm[d[5:]][0 if col == "hdd" else 1] if nm and d[5:] in nm else None for d in ds]
    cols_ = [UPC if (nv[i] is not None and bl.at[d, col] >= nv[i]) else DNC for i, d in enumerate(ds)]
    lbl = [f"{dt.date.fromisoformat(d):%a %m-%d}" for d in ds]
    fig.add_trace(go.Bar(x=lbl, y=[float(bl.at[d, col]) for d in ds], marker_color=cols_, name=f"Blend {M}"))
    if nm:
        fig.add_trace(go.Scatter(x=lbl, y=nv, mode="lines", name="30Y normal", line=dict(color="#cfd8dc", dash="dot")))
    fig.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=30, b=10), title=f"Daily {M}: blend vs 30Y normal",
                      legend=dict(orientation="h", y=-0.35), yaxis_title=f"{M}/day")
    fig.update_xaxes(type="category", tickangle=-60)
    st.plotly_chart(fig, width="stretch")

    # ---- the same forecast in GW
    try:
        lo = D.load_outlook(reg, mode, bl, H)
    except Exception as e:
        lo = None
        st.caption(f"Load forecast unavailable: {str(e)[:80]}")
    if lo:
        st.markdown("**What it means for electric load**")
        g, g7 = lo["days"], lo["days"].iloc[:7]
        pk = g7["peak"].idxmax()
        k = st.columns(4)
        vs_n = lambda a, b: None if b.isna().any() else f"{(a - b).mean():+.1f} GW vs normal"
        k[0].metric("Avg load, next 7d", f"{g7['avg'].mean():.1f} GW", vs_n(g7["avg"], g7["avg_n"]), delta_color="off")
        k[1].metric("Avg load, days 8-14", f"{g['avg'].iloc[7:14].mean():.1f} GW" if len(g) >= 14 else "n/a", vs_n(g["avg"].iloc[7:14], g["avg_n"].iloc[7:14]) if len(g) >= 14 else None, delta_color="off")
        k[2].metric("Highest hour, next 7d", f"{g7['peak'].max():.1f} GW", f"{dt.date.fromisoformat(pk):%a %b %d}", delta_color="off", delta_arrow="off")
        k[3].metric(f"Load change vs {H}h run", "n/a" if lo["rev"][7] is None else f"{lo['rev'][7]:+.1f} GW", None if lo["rev"][14] is None else f"{lo['rev'][14]:+.1f} GW over days 1-14", delta_color="off", delta_arrow="off")
        f3 = go.Figure()
        gl = [f"{dt.date.fromisoformat(d):%a %m-%d}" for d in g.index]
        f3.add_trace(go.Scatter(x=gl, y=g["peak"], mode="lines+markers", name="Highest hour", line=dict(color="#ef553b")))
        f3.add_trace(go.Scatter(x=gl, y=g["avg"], mode="lines+markers", name="Daily average", line=dict(color="#4c9be8")))
        if g["avg_n"].notna().all():
            f3.add_trace(go.Scatter(x=gl, y=g["avg_n"], mode="lines", name="Daily average, normal weather", line=dict(color="#cfd8dc", dash="dot")))
        f3.update_layout(template="plotly_dark", height=280, margin=dict(l=10, r=10, t=30, b=10), title=f"{reg} load forecast", legend=dict(orientation="h", y=-0.4), yaxis_title="GW")
        f3.update_xaxes(type="category", tickangle=-60)
        st.plotly_chart(f3, width="stretch")
        st.caption(f"Estimated from the blend's HDD and CDD, the weekday and holidays, fitted to metered load through {lo['through']}. On days it had not seen, with the weather that actually "
                   f"happened, it missed the daily average by {lo['mape']['avg']:.1f}% and the highest hour by {lo['mape']['peak']:.1f}%. Forecast weather adds to that, more so after day 7.")

    # weekly table
    wr = []
    for w in range(4):
        wd = list(bl.index[7 * w:7 * w + 7])
        if len(wd) < 4:
            break
        tot = float(bl.loc[wd, col].sum())
        r = {"Week": f"Wk{w + 1} {wd[0][5:]} to {wd[-1][5:]}", "Days": len(wd), M: tot}
        for lab, wh in (("30Y", 30), ("10Y", 10)):
            n_ = nsum(nm, wd, wh)
            r[f"Normal {lab}"] = n_
            r[f"vs {lab}"] = None if n_ is None else tot - n_
        wr.append(r)
    if wr:
        wdf = pd.DataFrame(wr)
        fm = {M: "{:.0f}", "Normal 30Y": "{:.0f}", "Normal 10Y": "{:.0f}", "vs 30Y": "{:+.0f}", "vs 10Y": "{:+.0f}"}
        st.dataframe(wdf.style.format(fm, na_rep="n/a"), hide_index=True, width="stretch")
        st.caption(f"Positive vs normal means {WORD[0]} than normal. Weeks with fewer than 7 days are partial; their normals cover the same days.")

    # ---- model spread
    st.markdown("**Who is driving the number**")
    d14 = list(bl.index[:14])
    rows = []
    for mk, (df, _) in mm.items():
        df = df[df.index >= Ti]
        r = {"Model": C.MODELS[mk][0], "Days": len(df)}
        for lab, ds_ in (("Next 7d", d7), ("Days 1-14", d14)):
            r[lab] = float(df.loc[ds_, col].sum()) if len(ds_) and all(x in df.index for x in ds_) else None
            r[f"{lab} vs blend"] = None if r[lab] is None else r[lab] - float(bl.loc[ds_, col].sum())
        rows.append(r)
    mdf = pd.DataFrame(rows)
    sd = mdf["Days 1-14"].std()
    mdf["Flag"] = ""
    if mdf["Days 1-14"].notna().sum() >= 3 and sd and sd > 0:
        for i in mdf.index:
            v = mdf.at[i, "Days 1-14 vs blend"]
            if v is not None and not pd.isna(v) and abs(v) > 1.5 * sd:
                mdf.at[i, "Flag"] = f"outlier ({WORD[0]})" if v > 0 else f"outlier ({WORD[1]})"
    fm = {"Next 7d": "{:.0f}", "Days 1-14": "{:.0f}", "Next 7d vs blend": "{:+.0f}", "Days 1-14 vs blend": "{:+.0f}"}
    st.dataframe(mdf.style.format(fm, na_rep="n/a"), hide_index=True, width="stretch")
    if mdf["Days 1-14"].notna().sum() >= 2:
        st.caption(f"Model range for days 1-14: {mdf['Days 1-14'].min():.0f} to {mdf['Days 1-14'].max():.0f} {M} (blend {bl.loc[d14, col].sum():.0f}). Short-range models (ICON, UKMO) only cover 7 days.")

    # ---- how the forecast for the SAME dates has moved across runs
    hist = []
    for nme in snaps[-14:]:
        try:
            b = D.snap_models(nme, reg, mode)[1]
        except Exception:
            continue
        if all(x in b.index for x in d14):
            hist.append({"run": nme, "d7": float(b.loc[d14[:7], col].sum()), "d14": float(b.loc[d14, col].sum())})
    if len(hist) >= 2:
        st.markdown("**How the forecast for the same days has moved**")
        hf = pd.DataFrame(hist)
        xl = [r[5:].replace("_", " ") for r in hf["run"]]
        for ycol, ttl in (("d7", f"{d14[0][5:]} to {d14[6][5:]} (days 1-7)"), ("d14", f"{d14[0][5:]} to {d14[-1][5:]} (days 1-14)")):
            f2 = go.Figure()
            f2.add_trace(go.Scatter(x=xl, y=hf[ycol], mode="lines+markers", line=dict(color=UPC), name=ttl))
            f2.update_layout(template="plotly_dark", height=230, margin=dict(l=10, r=10, t=35, b=10), title=f"Total {M}: {ttl}", yaxis_title=f"{M}", showlegend=False)
            f2.update_xaxes(type="category", tickangle=-60, nticks=8)
            f2.update_yaxes(range=[hf[ycol].min() - 3, hf[ycol].max() + 3])
            st.plotly_chart(f2, width="stretch")
        st.caption(f"Each point is one saved run's total {M} for the SAME calendar days, so a rising line means forecasts keep trending {WORD[0]}.")

# ================================================================ all regions
st.subheader("All regions")
if dsk is not None and len(dsk):
    gw = {}
    try:
        for r_, b_ in D.blends(snaps[-1], mode).items():
            o_ = D.load_outlook(r_, mode, b_)
            gw[r_] = None if o_ is None else float((o_["days"]["avg"] - o_["days"]["avg_n"]).iloc[:7].mean())
    except Exception:
        gw = {}
    if gw:
        dsk = dsk.copy()
        dsk.insert(3, "GW vs normal (7d)", dsk["Region"].map(gw).astype(float))
    fm = {c: "{:+.0f}" for c in dsk.columns if c.startswith("vs") or c.startswith("Δ")} | {"Next 14d": "{:.0f}", "GW vs normal (7d)": "{:+.1f}"}
    hi = lambda r: ["background-color: rgba(76,155,232,.18)" if r["Region"] == reg else "" for _ in r]
    st.dataframe(dsk.style.format(fm, na_rep="n/a").apply(hi, axis=1), hide_index=True, width="stretch")
    mv = dsk.dropna(subset=[chg])
    if len(mv):
        top = mv.loc[mv[chg].abs().idxmax()]
        st.markdown(f"**Biggest mover:** {top['Region']}: {top['Read']}")
elif dsk is not None:
    st.info(f"No {C.MODES[mode].lower()} snapshots saved yet. The next model-snapshot run creates them.")

# ================================================================ live detail for the selected region (loads only the chosen panel)
st.subheader(f"More on {reg}")
sec = st.segmented_control("Panel", ["Odds", "Peak temps", "Events & alerts", "Drivers"], default="Odds", key="td_sec", label_visibility="collapsed") or "Odds"

if sec == "Odds":
    try:
        stored = D.odds_models(reg, mode)
        E = None if stored else D.ens_members(reg, ("ecens", "aifs", "gefs", "geps"), mode, Ti)
        rows = []
        for lab, a, b in (("Days 1-7", 0, 7), ("Days 8-14", 7, 14), ("Days 1-14", 0, 14), ("Days 15-21", 14, 21), ("Days 22-28", 21, 28)):
            if stored:
                vals, wts, used = PRE.pooled_from(stored, lab, col)
            else:
                vals, wts, used = TR.pooled(E, a, b, col) if E else (None, None, [])
            if vals is None:
                continue
            ds_ = [(T + dt.timedelta(k)).isoformat() for k in range(a, b)]
            n30 = nsum(nm, ds_)
            r = {"Period": lab, "P10": TR.wpct(vals, wts, 10), "P50": TR.wpct(vals, wts, 50), "P90": TR.wpct(vals, wts, 90), "30Y normal": n30}
            r[f"Chance {WORD[0]} than 30Y"] = None if n30 is None else TR.exceed(vals, wts, n30)
            r["Models"] = len(used)
            rows.append(r)
        if rows:
            df = pd.DataFrame(rows)
            fm = {"P10": "{:.0f}", "P50": "{:.0f}", "P90": "{:.0f}", "30Y normal": "{:.0f}", f"Chance {WORD[0]} than 30Y": "{:.0f}%"}
            st.dataframe(df.style.format(fm, na_rep="n/a"), hide_index=True, width="stretch")
            st.caption(f"Pooled ensemble members (each model equal weight) of total {M} for each period. Pick any threshold on Trader tools > Odds.")
        else:
            st.info("Ensemble data unavailable right now.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:90]}")

elif sec == "Peak temps":
    try:
        ex = D.extreme_frames(reg, mode)
        if not ex:
            st.info("Daily high/low members unavailable right now.")
        else:
            hot = col == "cdd"
            ef = ex["high" if hot else "low"].head(12).reset_index(drop=True)
            i0 = ef["extreme"].idxmax() if hot else ef["extreme"].idxmin()
            k = st.columns(3)
            k[0].metric("Hottest day (mean high)" if hot else "Coldest morning (mean low)", f"{ef['mean'].max() if hot else ef['mean'].min():.0f}°F", ef.at[ef['mean'].idxmax() if hot else ef['mean'].idxmin(), "date"][5:], delta_color="off")
            k[1].metric("Most extreme single member", f"{ef.at[i0, 'extreme']:.0f}°F", ef.at[i0, "date"][5:], delta_color="off")
            k[2].metric("P10 / P90 on that day", f"{ef.at[i0, 'p10']:.0f} / {ef.at[i0, 'p90']:.0f}°F")
            f3 = go.Figure()
            x = [d[5:] for d in ef["date"]]
            f3.add_trace(go.Scatter(x=x, y=ef["p90"], mode="lines", line=dict(width=0), showlegend=False))
            f3.add_trace(go.Scatter(x=x, y=ef["p10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(76,155,232,.25)", name="P10-P90"))
            f3.add_trace(go.Scatter(x=x, y=ef["mean"], mode="lines+markers", name="Mean"))
            f3.add_hline(y=95 if hot else 32, line_dash="dash", line_color="#cfd8dc")
            f3.update_layout(template="plotly_dark", height=280, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), yaxis_title="°F")
            st.plotly_chart(f3, width="stretch")
            st.caption(("Daily HIGHS" if hot else "Daily LOWS") + ", EC ENS + GEFS members. " + ("Afternoon highs drive summer peak load." if hot else "Morning lows drive winter peak load.") + f" Dashed line = {95 if hot else 32}°F.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:90]}")

elif sec == "Events & alerts":
    try:
        fx, alr = D.events(reg)
        fl = C.flag_days(fx)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Flagged days (next 16)**")
            if len(fl):
                st.dataframe(fl, hide_index=True, width="stretch")
            else:
                st.caption("No snow, extreme temperature, wind or heavy-rain days flagged.")
        with c2:
            st.markdown("**Active NWS alerts**")
            if alr:
                st.dataframe(pd.DataFrame(alr), hide_index=True, width="stretch")
            else:
                st.caption("None of the tracked alert types are active (or the NWS feed is unavailable).")
        st.caption("Flags use the most extreme city in the region. Full table on Models > Events.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:90]}")

else:
    try:
        ix, oni, ierr = D.indices()
        MEAN = {"PNA": "positive tends to put a western ridge and eastern trough", "NAO": "negative favors eastern cold and blocking", "AO": "negative lets Arctic air spill south"}
        rows = []
        for kx, s in ix.items():
            obs = s[s.index <= Ti]
            if not len(s) or not len(obs):
                continue
            rows.append({"Index": kx, "Latest": float(obs.iloc[-1]), "In ~16 days": float(s.iloc[-1]), "Trend": float(s.iloc[-1] - obs.iloc[-1]), "What a sign means": MEAN.get(kx, "")})
        k = st.columns(4)
        for c, r in zip(k, rows):
            c.metric(r["Index"], f"{r['Latest']:+.1f}", f"{r['In ~16 days']:+.1f} in ~16d", delta_color="off")
        if oni:
            k[3].metric(f"ENSO (ONI {oni[0]})", f"{oni[1]:+.1f}", "El Niño" if oni[1] >= .5 else "La Niña" if oni[1] <= -.5 else "Neutral", delta_color="off")
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"Latest": "{:+.1f}", "In ~16 days": "{:+.1f}", "Trend": "{:+.1f}"}), hide_index=True, width="stretch")
        st.caption("CPC GFS-based daily teleconnection indices (observed, then latest forecast). Rules of thumb for winter in the eastern US; weaker in summer. Charts on Models > Indices.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:90]}")

# ================================================================ gas & power watch (live, cached for an hour)
st.subheader("Gas & power watch")
st.caption("Market-wide: these do not change with the region above.")
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("**Storage weeks, ConUS Gas**")
    try:
        per = TR.periods(T, n_weeks=3, n_months=0)
        start = TR.earliest_start(per)
        act = D.actual("ConUS Gas", start.isoformat(), mode) if start < T else None
        bd = D.snap_models(snaps[-1], "ConUS Gas", mode)[1]
        pf = TR.period_frame(per, bd, act, D.norm("ConUS Gas", mode), T, col)
        if len(pf):
            show = pf[["Period", "Total"] + [c for c in ("vs 30Y",) if c in pf.columns]]
            st.dataframe(show.style.format({"Total": "{:.0f}", "vs 30Y": "{:+.0f}"}, na_rep="–"), hide_index=True, width="stretch")
            st.caption(f"{M} by EIA storage week (Sat-Fri). More detail on Trader tools.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:70]}")

with c2:
    st.markdown("**Gas freeze-off watch**")
    try:
        bt, lows, _, _ = D.basins()
        names = list(TR.BASINS)
        on = np.array([v[3] for v in TR.BASINS.values()], float)
        sev = np.array([v[4] for v in TR.BASINS.values()], float)
        bc = np.array([v[2] for v in TR.BASINS.values()], float)
        e_on, e_sev = TR.exposed(lows, on, bc), TR.exposed(lows, sev, bc)
        p1 = int(np.nanargmax(e_on))
        st.metric("Peak production at/below onset", f"{e_on[p1]:.0f} Bcf/d", bt[p1][5:] if e_on[p1] > 0 else "none in 16 days", delta_color="off")
        i, j = np.unravel_index(np.nanargmin(lows), lows.shape)
        st.caption(f"Coldest basin low: {names[i]} {lows[i, j]:.0f}°F on {bt[j][5:]}. Severe-level exposure peaks at {e_sev.max():.0f} Bcf/d. Default thresholds, editable on Trader tools.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:70]}")

with c3:
    zone = "ERCOT" if reg == "ERCOT" else "PJM"
    st.markdown(f"**{zone} wind (EC ENS)**")
    try:
        parts, errs = D.renew(zone, Ti, ("ecens",))
        if not parts:
            st.caption("Wind data unavailable right now.")
        else:
            wf = TR.cf_frame(parts, "wind")
            w7 = wf.head(7)
            jw = int(w7["mean"].idxmin())
            st.metric("Next 7d avg wind CF", f"{w7['mean'].mean() * 100:.0f}%", f"calmest {w7.at[jw, 'date'][5:]}: {w7.at[jw, 'mean'] * 100:.0f}%", delta_color="off")
            wreg = "ERCOT" if zone == "ERCOT" else (reg if reg.startswith("PJM") else "PJM RTO")
            bdp = D.snap_models(snaps[-1], wreg, mode)[1]
            bdp = bdp[bdp.index >= Ti]
            thr = float(np.percentile(bdp[col].head(14), 67)) if len(bdp) >= 7 else None
            flag = []
            for _, r in wf.head(10).iterrows():
                d = r["date"]
                if thr is not None and d in bdp.index and r["mean"] < 0.20 and bdp.at[d, col] >= thr:
                    flag.append(d[5:])
            st.caption(("Cold & calm days: " if col == "hdd" else "Hot & calm days: ") + (", ".join(flag) if flag else "none in the next 10 days")
                       + f" (wind CF under 20% and {M} in the top third of the next 14 days for {wreg}). Details on Trader tools.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:70]}")

st.divider()
l1, l2, l3, l4 = st.columns(4)
for c, (path, label) in zip((l1, l2, l3, l4), (("views/models.py", "📊 Models"), ("views/run_compare.py", "🔁 Run vs Run"), ("views/trader_tools.py", "⚡ Trader tools"), ("views/summary.py", "🖨️ Summary"))):
    try:
        c.page_link(path, label=label)
    except Exception:
        pass
