import json
import numpy as np, pandas as pd, streamlit as st
from ddd import core as C, trader as TR, ui, data as D

T = C.today_est()
st.title("🏠 Today")
st.caption(f"{T:%A %b %d, %Y}")
_, col, mode = ui.controls(reg=False)
snaps = C.list_snaps()
if not snaps:
    st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    st.stop()

# ---- alerts from the snapshot job
try:
    al = json.loads((C.DATA / "alerts.json").read_text())
    for a in al.get("alerts", []):
        st.warning(f"**{a['region']}** Wk1-2 {a['metric']} {a['rev']:+.1f} degree-days vs prior snapshot ({al['run'][:16]}Z)")
except Exception:
    pass

# ---- desk strip (fast: saved runs only)
hrs = st.segmented_control("Compare latest run with the run from", ["12h", "24h"], default="24h", key="td_h") or "24h"
H = int(hrs[:-1])
try:
    dsk = D.desk(mode, col, H)
except Exception as e:
    dsk = None
    st.caption(f"Desk strip unavailable: {str(e)[:80]}")

if dsk is not None and len(dsk):
    chg = [c for c in dsk.columns if c.startswith("Δ")][0]
    up_w = [c for c in dsk.columns if c.startswith("Models ")][0]
    dn_w = [c for c in dsk.columns if c.startswith("Models ")][1]
    k = st.columns(4)
    for c, r in zip(k[:2], ("PJM RTO", "ConUS Gas")):
        row = dsk[dsk.Region == r]
        if len(row):
            row = row.iloc[0]
            c.metric(f"{r}: next 14d {col.upper()}", f"{row['Next 14d']:.0f}", None if pd.isna(row["vs 30Y"]) else f"{row['vs 30Y']:+.0f} vs 30Y", delta_color="off")
    mv = dsk.dropna(subset=[chg])
    if len(mv):
        top = mv.loc[mv[chg].abs().idxmax()]
        k[2].metric("Biggest mover", top["Region"], f"{top[chg]:+.0f} DD vs {H}h run", delta_color="off")
    pj = dsk[dsk.Region == "PJM RTO"]
    if len(pj):
        p = pj.iloc[0]
        tot = int(p[up_w] + p[dn_w] + p["Flat"])
        k[3].metric("PJM RTO model consensus", f"{int(p[up_w])} {up_w.split()[1]}" if tot else "n/a", f"{int(p[dn_w])} {dn_w.split()[1]}, {int(p['Flat'])} flat of {tot}" if tot else None, delta_color="off")
    fm = {c: "{:+.0f}" for c in dsk.columns if c.startswith("vs") or c.startswith("Δ")} | {"Next 14d": "{:.0f}"}
    st.dataframe(dsk.style.format(fm, na_rep="n/a"), hide_index=True, use_container_width=True)
    if len(mv):
        st.markdown(f"**Biggest mover:** {top['Region']}: {top['Read']}")
elif dsk is not None:
    st.info(f"No {C.MODES[mode].lower()} snapshots saved yet. The next model-snapshot run creates them.")

# ---- gas & power watch (slower: pulls live data, cached for an hour)
st.subheader("Gas & power watch")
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
            st.dataframe(show.style.format({"Total": "{:.0f}", "vs 30Y": "{:+.0f}"}, na_rep="–"), hide_index=True, use_container_width=True)
            st.caption(f"{col.upper()} by EIA storage week (Sat-Fri). More detail on Trader tools.")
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
    st.markdown("**PJM wind (EC ENS)**")
    try:
        parts, errs = D.renew("PJM", T.isoformat(), ("ecens",))
        if not parts:
            st.caption("Wind data unavailable right now.")
        else:
            wf = TR.cf_frame(parts, "wind")
            w7 = wf.head(7)
            jw = int(w7["mean"].idxmin())
            st.metric("Next 7d avg wind CF", f"{w7['mean'].mean() * 100:.0f}%", f"calmest {w7.at[jw, 'date'][5:]}: {w7.at[jw, 'mean'] * 100:.0f}%", delta_color="off")
            bdp = D.snap_models(snaps[-1], "PJM RTO", mode)[1]
            flag = []
            for _, r in wf.head(10).iterrows():
                d = r["date"]
                if d in bdp.index and r["mean"] < 0.20 and bdp.at[d, col] >= (35 if col == "hdd" else 12):
                    flag.append(d[5:])
            st.caption(("Cold & calm days: " if col == "hdd" else "Hot & calm days: ") + (", ".join(flag) if flag else "none in the next 10 days") + ". Details on Trader tools.")
    except Exception as e:
        st.caption(f"Unavailable: {str(e)[:70]}")

st.divider()
l1, l2, l3, l4 = st.columns(4)
for c, (path, label) in zip((l1, l2, l3, l4), (("views/models.py", "📊 Models"), ("views/run_compare.py", "🔁 Run vs Run"), ("views/trader_tools.py", "⚡ Trader tools"), ("views/summary.py", "🖨️ Summary"))):
    try:
        c.page_link(path, label=label)
    except Exception:
        pass
