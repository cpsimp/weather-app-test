import datetime as dt
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, trader as TR, pre as PRE, ui, data as D

T = C.today_est()
START = T
st.title("⚡ Trader tools")
reg, col, mode = ui.controls()
M, hdd = col.upper(), col == "hdd"
snaps = C.list_snaps()
if not snaps:
    st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    st.stop()
bdl = D.snap_models(snaps[-1], reg, mode)[1]
nm = D.norm(reg, mode)

SECS = ["Storage weeks", "Odds", "Peak temps", "Gas freeze watch", "Wind & solar"]
sec = st.segmented_control("Tool", SECS, default="Storage weeks", key="tt_sec", label_visibility="collapsed") or "Storage weeks"
# only the chosen tool loads its data, so the page stays quick

# ---------------------------------------------------------------- storage weeks and months
if sec == "Storage weeks":
    st.subheader(f"{reg}: {M} by EIA storage week and month")
    if bdl.empty:
        st.info(f"No {C.MODES[mode].lower()} snapshots saved yet.")
    else:
        per = TR.periods(T)
        try:
            act = D.actual(reg, TR.earliest_start(per).isoformat(), mode) if TR.earliest_start(per) < T else None
        except Exception as e:
            act = None
            st.caption(f"Observed days unavailable ({str(e)[:60]}); totals use forecast days only.")
        pf = TR.period_frame(per, bdl, act, nm, T, col)
        if len(pf):
            fm = {c: "{:.0f}" for c in ("Observed", "Forecast", "Total", "Normal 30Y", "Normal 10Y")} | {c: "{:+.0f}" for c in ("vs 30Y", "vs 10Y")}
            st.dataframe(pf.style.format({k: v for k, v in fm.items() if k in pf.columns}, na_rep="–"), hide_index=True, width="stretch")
            st.caption("Storage weeks run Saturday to Friday and the EIA report comes the following Thursday. Months are observed days so far plus the blended forecast; "
                       "'Days' shows how many days are covered (later periods may be partial because the models run out). vs-normal compares only the covered days.")

# ---------------------------------------------------------------- exceedance odds
if sec == "Odds":
    st.subheader(f"{reg}: odds of exceeding a number")
    stored = D.odds_models(reg, mode)
    E = None if stored else D.ens_members(reg, ("ecens", "aifs", "gefs", "geps"), mode, T.isoformat())
    spans = {"Days 1-7": (0, 7), "Days 8-14": (7, 14), "Days 1-14": (0, 14), "Days 15-21": (14, 21), "Days 22-28": (21, 28), "Days 1-28": (0, 28)}
    c1, c2 = st.columns(2)
    sp = c1.selectbox("Period", list(spans), index=2)
    a_, b_ = spans[sp]
    vals, wts, used = PRE.pooled_from(stored, sp, col) if stored else TR.pooled(E, a_, b_, col) if E else (None, None, [])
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
            idx = 0 if hdd else 1
            ds = [(START + dt.timedelta(days=j)).isoformat()[5:] for j in range(a_, b_)]
            nv = [nm[d][idx] for d in ds if d in nm]
            if nv:
                fg.add_vline(x=sum(nv), line_color="#facc15", line_dash="dot", annotation_text="30Y normal")
        fg.update_layout(height=260, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), xaxis_title=f"{M} total, {sp}", yaxis_title="share of members", bargap=.05)
        st.plotly_chart(fg, width="stretch")
        st.caption("Built from every ensemble member of " + ", ".join(C.MODELS[u][0] for u in used) + " covering the whole period, each model weighted equally. "
                   "Treat it as the models' own odds, not a calibrated probability.")

# ---------------------------------------------------------------- peak-load temperatures
if sec == "Peak temps":
    st.subheader(f"{reg}: daily lows and highs")
    X = D.extreme_frames(reg, mode)
    if X:
        hot = not hdd
        ef = X["high" if hot else "low"]
        if len(ef):
            fx2 = go.Figure()
            xs = pd.to_datetime(ef.date)
            fx2.add_scatter(x=xs, y=ef.p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
            fx2.add_scatter(x=xs, y=ef.p10, line=dict(width=0), fill="tonexty", fillcolor="rgba(148,163,184,.25)", name="P10-P90")
            fx2.add_scatter(x=xs, y=ef["mean"], name="Mean", line=dict(color="white", width=3))
            fx2.add_scatter(x=xs, y=ef.extreme, name="Hottest member" if hot else "Coldest member", line=dict(color="#ef4444" if hot else "#38bdf8", dash="dot"))
            fx2.add_hline(y=95 if hot else 32, line_color="#facc15", line_dash="dash")
            fx2.update_layout(height=320, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.25),
                              yaxis_title="°F (weighted across the region's cities)", hovermode="x unified")
            fx2.update_xaxes(tickformat="%a %b %d", dtick=2 * 86400000, tickangle=-45)
            st.plotly_chart(fx2, width="stretch")
            i0 = ef["extreme"].idxmax() if hot else ef["extreme"].idxmin()
            st.caption(("Daily HIGHS" if hot else "Daily LOWS") + f", EC ENS + GEFS members pooled. Most extreme single member: {ef.at[i0, 'extreme']:.0f}°F on {ef.at[i0, 'date']}. "
                       "Morning lows drive winter peak load and afternoon highs drive summer peak. Dashed line = " + ("95°F" if hot else "32°F") + ".")
    else:
        st.caption("Daily high/low members unavailable right now.")

# ---------------------------------------------------------------- gas freeze-off watch
if sec == "Gas freeze watch":
    st.subheader("Gas production freeze-off watch (next 16 days)")
    try:
        bt, lows, snow, gust = D.basins()
        names = list(TR.BASINS)
        with st.expander("Freeze thresholds by basin (my default estimates, editable)"):
            ed = st.data_editor(TR.basin_defaults(), hide_index=True, width="stretch", disabled=["Basin", "Confidence"], key="frz_tbl")
            st.caption("Onset = forecast low where freeze-offs typically start; severe = where losses typically get large. Only the Permian range is directly from published analysis "
                       "(SynMax: Midland lows of 20-35F, accelerating below 20F). The others are my estimates calibrated to Uri (2021), Elliott (2022) and Heather (2024), "
                       "and Bcf/d are rough 2025 figures. Duration, wind, ice and power outages matter as much as the number, so use this to prioritise, not to size a position.")
        on, sev, bc = (ed[c].astype(float).values for c in ("Onset low °F", "Severe low °F", "Bcf/d (approx)"))
        hm = go.Figure(go.Heatmap(z=lows - on[:, None], x=pd.to_datetime(bt), y=names, customdata=lows, zmin=-25, zmax=25,
                                  colorscale=[[0, "#7c3aed"], [.4, "#38bdf8"], [.5, "#1e293b"], [1, "#fb923c"]],
                                  hovertemplate="%{y} %{x|%a %b %d}<br>low %{customdata:.0f}°F (%{z:+.0f} vs onset)<extra></extra>", colorbar=dict(title="Low vs onset °F")))
        hm.update_layout(height=300, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0))
        hm.update_xaxes(tickformat="%b %d", dtick=2 * 86400000, tickangle=-45)
        st.plotly_chart(hm, width="stretch")
        e_on, e_sev = TR.exposed(lows, on, bc), TR.exposed(lows, sev, bc)
        p1, p2 = int(np.nanargmax(e_on)), int(np.nanargmax(e_sev))
        k = st.columns(4)
        k[0].metric("Peak production at/below onset", f"{e_on[p1]:.0f} Bcf/d", f"{bt[p1][5:]}", delta_color="off")
        k[1].metric("Peak at/below severe", f"{e_sev[p2]:.0f} Bcf/d", f"{bt[p2][5:]}" if e_sev[p2] > 0 else "none", delta_color="off")
        k[2].metric("Days any basin at onset", f"{int((e_on > 0).sum())}")
        k[3].metric("Share of listed production at peak", f"{e_on[p1] / bc.sum() * 100:.0f}%")
        fb = go.Figure()
        fb.add_bar(x=pd.to_datetime(bt), y=e_on, name="At/below onset", marker_color="#38bdf8")
        fb.add_bar(x=pd.to_datetime(bt), y=e_sev, name="At/below severe", marker_color="#7c3aed")
        fb.update_layout(barmode="overlay", height=230, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Bcf/d exposed", legend=dict(orientation="h", y=-.3))
        fb.update_xaxes(tickformat="%b %d", dtick=2 * 86400000, tickangle=-45)
        st.plotly_chart(fb, width="stretch")
        bs = TR.basin_summary(bt, lows, on, sev, bc, names)
        st.dataframe(bs.style.format({"Bcf/d": "{:.1f}", "Onset °F": "{:.0f}", "Severe °F": "{:.0f}", "Coldest low": "{:.0f}"}), hide_index=True, width="stretch")
        st.caption("Exposed = production in basins whose forecast low is at or below that basin's threshold that day. A deterministic forecast at one point per basin; "
                   "several days in a row at or below onset (see Longest run) is what usually produces real losses.")
    except Exception as e:
        st.caption(f"Basin forecast unavailable: {str(e)[:80]}")

# ---------------------------------------------------------------- wind and solar
if sec == "Wind & solar":
    zone = st.pills("Zone", list(TR.SITES), default="PJM", key="ws_zone", label_visibility="collapsed") or "PJM"
    Z = TR.SITES[zone]
    with st.expander("Installed capacity (GW, approximate: edit to your own figures)"):
        c1, c2 = st.columns(2)
        capw = c1.number_input("Wind GW", 0.0, 200.0, float(Z["cap"]["wind"]), 0.5, key=f"cw_{zone}")
        caps = c2.number_input("Solar GW", 0.0, 200.0, float(Z["cap"]["solar"]), 0.5, key=f"cs_{zone}")
        st.caption("Defaults are my rough estimates of installed nameplate, not official figures. Capacity factors do not depend on them; they only scale the GW numbers.")
    parts, errs = D.renew(zone, T.isoformat())
    if not parts:
        st.warning("Wind and solar ensemble data isn't available right now. " + " | ".join(errs))
    else:
        st.caption("Models used: " + ", ".join(C.MODELS[k][0] for k in parts) + (f" · skipped: {' | '.join(errs)}" if errs else ""))
        wf, sf = TR.cf_frame(parts, "wind"), TR.cf_frame(parts, "solar")

        def fan(df, title, color, lowlbl):
            fg = go.Figure()
            xs = pd.to_datetime(df.date)
            fg.add_scatter(x=xs, y=df.p90 * 100, line=dict(width=0), showlegend=False, hoverinfo="skip")
            fg.add_scatter(x=xs, y=df.p10 * 100, line=dict(width=0), fill="tonexty", fillcolor="rgba(148,163,184,.25)", name="P10-P90")
            fg.add_scatter(x=xs, y=df["mean"] * 100, name="Mean", line=dict(color=color, width=3))
            fg.add_scatter(x=xs, y=df.low * 100, name=lowlbl, line=dict(color="#94a3b8", dash="dot"))
            fg.update_layout(height=300, template="plotly_dark", margin=dict(l=0, r=0, t=26, b=0), title=dict(text=title, font=dict(size=14)),
                             legend=dict(orientation="h", y=-.3), yaxis_title="Daily average capacity factor, %", yaxis_range=[0, None], hovermode="x unified")
            fg.update_xaxes(tickformat="%a %b %d", dtick=2 * 86400000, tickangle=-45)
            return fg

        k = st.columns(4)
        w7, s7 = wf.head(7), sf.head(7)
        k[0].metric("Wind, next 7d avg", f"{w7['mean'].mean() * 100:.0f}% · {w7['mean'].mean() * capw:.1f} GW", delta_color="off")
        jw = int(w7["mean"].idxmin())
        k[1].metric("Calmest day (mean)", f"{w7.at[jw, 'mean'] * 100:.0f}%", f"{w7.at[jw, 'date'][5:]}", delta_color="off")
        k[2].metric("Solar, next 7d avg", f"{s7['mean'].mean() * 100:.0f}% · {s7['mean'].mean() * caps:.1f} GW", delta_color="off")
        js = int(s7["mean"].idxmin())
        k[3].metric("Dimmest day (mean)", f"{s7.at[js, 'mean'] * 100:.0f}%", f"{s7.at[js, 'date'][5:]}", delta_color="off")
        g1, g2 = st.columns(2)
        g1.plotly_chart(fan(wf, "Wind: daily average capacity factor", "#38bdf8", "Calmest member"), width="stretch")
        g2.plotly_chart(fan(sf, "Solar: daily average capacity factor", "#facc15", "Dimmest member"), width="stretch")

        st.subheader(f"{zone}: weather demand vs renewable supply")
        regname = Z["reg"]
        bd = D.snap_models(snaps[-1], regname, mode)[1]
        rows = []
        for _, r in wf.head(10).iterrows():
            d = r["date"]
            srow = sf[sf.date == d]
            row = {"Date": d[5:], f"Blend {M}": bd.at[d, col] if len(bd) and d in bd.index else None,
                   "Wind CF %": r["mean"] * 100, "Wind P10-P90 %": f"{r.p10 * 100:.0f}-{r.p90 * 100:.0f}", "Wind GW": r["mean"] * capw,
                   "Solar CF %": float(srow["mean"].iloc[0]) * 100 if len(srow) else None, "Solar GW": float(srow["mean"].iloc[0]) * caps if len(srow) else None}
            dd = row[f"Blend {M}"]
            flag = ""
            if dd is not None and r["mean"] < 0.20:
                if hdd and dd >= 35:
                    flag = "Cold & calm"
                elif (not hdd) and dd >= 12:
                    flag = "Hot & calm"
            row["Flag"] = flag
            rows.append(row)
        st.dataframe(pd.DataFrame(rows).style.format({f"Blend {M}": "{:.0f}", "Wind CF %": "{:.0f}", "Wind GW": "{:.1f}", "Solar CF %": "{:.0f}", "Solar GW": "{:.1f}"}, na_rep="n/a"),
                     hide_index=True, width="stretch")
        st.caption("Flag = high weather demand (HDD 35+ or CDD 12+ for the day) together with a mean wind capacity factor under 20%. These cutoffs are rules of thumb. "
                   "Blend degree-days come from the latest saved snapshot for the selected weighting.")
        with st.expander("How this is built, and what to be careful about"):
            st.markdown(f"""
- **Data:** hourly 100 m wind speed and surface solar radiation from every ensemble member of {", ".join(C.MODELS[k][0] for k in parts)} at representative generation areas, not at cities.
- **Wind:** each hour's wind speed goes through a generic turbine curve (cut-in 3 m/s, full output at 12 m/s, cut-out 25 m/s), averaged over the sites, then over the day.
- **Solar:** capacity factor = radiation / 1000 W/m² x 0.85, averaged over the day including night. A daily average of 20-25% is a strong summer day.
- **Sites and weights (approximate):** {"; ".join(f"{fuel} " + ", ".join(f"{n} {v[2]}" for n, v in Z[fuel].items()) for fuel in ("wind", "solar"))}.
- **Limits:** grid-scale model winds smooth out local conditions, there is no curtailment, icing or outage modelling, and my site weights are guesses. Treat it as a relative signal, not an absolute generation forecast.
""")
