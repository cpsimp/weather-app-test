import datetime as dt
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, runs as R, ui

st.set_page_config(page_title="Run vs run", page_icon="🔁", layout="wide")
ui.theme()
st.title("🔁 Run-vs-run model comparison")
mode = ui.weighting()
T = C.today_est()
LAB = {k: v[0] for k, v in C.MODELS.items()}
if not C.list_snaps():
    st.info("No snapshots yet.")
    st.stop()
reg = st.pills("Region", list(C.REG), default="PJM RTO", label_visibility="collapsed") or "PJM RTO"
m = st.segmented_control("Metric", ["HDD", "CDD"], default="HDD", label_visibility="collapsed") or "HDD"
dl = {"6h": 6, "12h (00Z vs 12Z)": 12, "24h (same cycle)": 24}
pick = st.segmented_control("Compare latest run with the run from", list(dl), default="12h (00Z vs 12Z)") or "12h (00Z vs 12Z)"
col, hrs = m.lower(), dl[pick]


@st.cache_data(ttl=600)
def store(r, md):
    return R.run_store(r, mode=md)


S = store(reg, mode)
if not S:
    st.info(f"No {C.MODES[mode].lower()} snapshots saved yet. The next model-snapshot run creates them.")
    st.stop()
cur, prv, rows = {}, {}, []
for mk, rn in S.items():
    L = max(rn)
    cur[mk] = rn[L][0]
    p = R.find_prior(rn, L, hrs)
    if p:
        prv[mk] = p[1]
    rows.append({"Model": LAB[mk], "Latest run": f"{L:%b %d %HZ}", "Cycle source": rn[L][1], "Compared with": f"{p[0]:%b %d %HZ}" if p else "–", "Match": p[2] if p else "none yet"})
with st.expander("Which runs are being compared", expanded=True):
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Each model is compared with its own run initialised exactly that many hours earlier. 'none yet' means that older run hasn't been saved. "
               "'inferred' cycles come from the usual model schedule when Open-Meteo doesn't report the run time. Only dates present in BOTH runs are compared.")
t1, t2 = st.tabs(["Short range: 15 days daily", "Long range: weekly"])

with t1:
    dates = [(T + dt.timedelta(i)).isoformat() for i in range(15)]
    lab = [f"{dt.date.fromisoformat(d):%a %b %d}" for d in dates]
    now_df = pd.DataFrame({LAB[k]: v[col].reindex(dates).values for k, v in cur.items()}, index=lab)
    now_df = now_df.dropna(how="all", axis=1)
    now_df["Mean"] = now_df.mean(axis=1)
    now_df["Spread"] = now_df.drop(columns="Mean").max(axis=1) - now_df.drop(columns="Mean").min(axis=1)
    dd = pd.DataFrame({LAB[k]: (cur[k][col].reindex(dates) - prv[k][col].reindex(dates)).values for k in prv}, index=lab).dropna(how="all", axis=1)
    dd["Mean change"] = dd.mean(axis=1)
    tint = lambda v: "" if pd.isna(v) or abs(v) < .05 else f"color:{'#38bdf8' if (v > 0) == (m == 'HDD') else '#fb923c'};font-weight:600"
    st.subheader(f"{reg}: latest run, daily {m}")
    st.dataframe(now_df.style.format("{:.1f}", na_rep="·"), use_container_width=True)
    st.subheader(f"Change vs run {pick.split()[0]} earlier (same valid dates)")
    if dd.empty:
        st.info("The older runs needed for this comparison haven't been saved yet. Try 6h, or check back after more snapshots.")
    else:
        st.dataframe(dd.style.map(tint).format("{:+.1f}", na_rep="·"), use_container_width=True)
        fig = go.Figure()
        for c in dd.columns[:-1]:
            fig.add_scatter(x=dd.index, y=dd[c], name=c, mode="lines+markers", line=dict(width=1.3))
        fig.add_bar(x=dd.index, y=dd["Mean change"], name="Mean change", marker_color="rgba(255,255,255,.25)")
        fig.update_layout(height=320, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.3), yaxis_title=f"Δ {m}/day")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Blue = colder (HDD up) / orange = milder for HDD; reversed for CDD. A blank means one of the two runs doesn't cover that day.")

with t2:
    mon = T + dt.timedelta(days=(7 - T.weekday()) % 7 or 7)
    weeks = [[(mon + dt.timedelta(7 * k + i)).isoformat() for i in range(7)] for k in range(6)]
    wl = [f"{w[0][5:]} to {w[-1][5:]}" for w in weeks]

    def wsum(d, w):
        s = d[col].reindex(w)
        return s.sum() if s.notna().all() else np.nan

    wk = pd.DataFrame({LAB[k]: [wsum(v, w) for w in weeks] for k, v in cur.items()}, index=wl).dropna(how="all", axis=1)
    nm = C.fetch_norm(reg, mode=mode)
    wk["Mean"] = wk.mean(axis=1)
    if nm:
        i = 0 if m == "HDD" else 1
        wk["30Y normal"] = [np.nansum([nm.get(d[5:], [np.nan] * 4)[i] for d in w]) for w in weeks]
    st.subheader(f"{reg}: Mon-Sun weeks, {m} totals (latest run)")
    st.dataframe(wk.style.format("{:.0f}", na_rep="·"), use_container_width=True)
    wd = pd.DataFrame({LAB[k]: [wsum(cur[k], w) - wsum(prv[k], w) for w in weeks] for k in prv}, index=wl).dropna(how="all", axis=1)
    st.subheader(f"Change vs run {pick.split()[0]} earlier (full weeks only)")
    if wd.empty:
        st.info("No week is fully covered by both runs yet for this comparison.")
    else:
        wd["Mean change"] = wd.mean(axis=1)
        st.dataframe(wd.style.map(tint).format("{:+.1f}", na_rep="·"), use_container_width=True)
        fig = go.Figure()
        for c in wd.columns[:-1]:
            fig.add_bar(x=wd.index, y=wd[c], name=c)
        fig.update_layout(barmode="group", height=320, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.3), yaxis_title=f"Δ {m}/week")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Weeks run Monday to Sunday by valid date, the same dates for every model and for both runs. A week is shown only if all 7 days exist in the run, "
               "so shorter-range models drop out of later weeks rather than being scaled.")
