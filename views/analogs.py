import datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from ddd import core as C, analog as AN, ui, data as D

T = C.today_est()
Ti = T.isoformat()
st.title("🕰️ Analog years")
reg, col, mode = ui.controls()
M = col.upper()
WORD = ("colder", "milder") if col == "hdd" else ("hotter", "cooler")
st.caption("Finds past years (1991 on) that look most like now, then shows what happened in weeks 3-6. A year can be matched on its temperature pattern "
           "(recent weather plus the current 2-week forecast), the AO / NAO / PNA circulation indices, the ENSO state, and the snow and precipitation regime. "
           "Treat it as a cross-check for the weeks the models handle worst, not a forecast.")
preset = st.segmented_control("Match on", list(AN.PRESETS) + ["Custom"], default="Balanced", key="an_preset", help="Balanced weights every ingredient; Temperature only is the original method.") or "Balanced"
if preset == "Custom":
    cc = st.columns(4)
    W = dict(temp=cc[0].slider("Temperature path", 0.0, 2.0, 1.0, 0.1), tele=cc[1].slider("AO / NAO / PNA", 0.0, 2.0, 0.8, 0.1),
             enso=cc[2].slider("ENSO", 0.0, 2.0, 0.5, 0.1), wx=cc[3].slider("Snow & precip", 0.0, 2.0, 0.4, 0.1))
else:
    W = AN.PRESETS[preset]

c1, c2, c3 = st.columns(3)
n_top = c1.slider("Analogs to use", 4, 15, 8)
shift = c2.slider("Allow timing shift (days)", 0, 20, 12, help="How far each year's window may slide earlier or later to find its best match.")
n_obs = c3.slider("Past days to match", 10, 35, 21)

snaps = C.list_snaps()
if not snaps:
    st.info("No snapshots yet.")
    st.stop()
mm, bl = D.snap_models(snaps[-1], reg, mode)
bl = bl[bl.index >= Ti]
hist = D.hist_dd(reg, mode)
if hist is None or len(hist) < 3000:
    have, total, _ = D.hist_status()
    st.info(f"The 1991-to-date history is still being saved by the snapshot job ({have} of {total} cities so far; it adds several per run, so it completes within a day or so). "
            "Come back after the next run." if have < total else "History looks incomplete for this region. Check the Status page.")
    st.stop()
extra, notes = {}, []
if W["tele"] > 0:
    ih, ierr = D.idx_hist()
    ix, _, _ = D.indices()
    if ih and ix:
        extra.update(idx_hist=ih, idx_now=ix)
    else:
        notes.append("AO / NAO / PNA history couldn't be downloaded from CPC" + (f" ({ierr[0]})" if ierr else "") + ", so circulation isn't used in the match.")
if W["enso"] > 0:
    oni_t = D.oni_table()
    if oni_t:
        extra["oni"] = oni_t
    else:
        notes.append("The ONI table couldn't be downloaded, so ENSO isn't used in the match.")
if W["wx"] > 0:
    wxh = D.wx_hist(reg, mode)
    if wxh is not None and len(wxh) > 3000:
        extra["wx"] = wxh
    else:
        notes.append("Snowfall and precipitation history couldn't be downloaded, so it isn't used in the match.")
try:
    R = AN.find(hist[col], bl[col], T, n_obs=n_obs, shift=shift, n_top=n_top, weights=W, **extra)
except ValueError as e:
    st.warning(f"Can't build analogs: {e}")
    st.stop()

an, base, cl = R["analogs"], R["base"], R["cl"]
for n_ in notes:
    st.warning(n_)
used = R["used"]
st.caption("Matching on: " + ", ".join(f"{AN.COMPONENT_LABEL[k]} ({R['weights'][k]:.1f})" for k in used) + ".")
wk = [lab for _, _, lab in AN.OUT_WEEKS]

# ---- what the models say for the same weeks (same climatology so the numbers are comparable)
mod = {}
for lo, hi, lab in AN.OUT_WEEKS:
    ds = [(T + dt.timedelta(k)).isoformat() for k in range(lo, hi)]
    if lo < 28 and all(d in bl.index for d in ds[:5]):
        ds = [d for d in ds if d in bl.index]
        mod[lab] = float(sum(bl.at[d, col] - cl[AN._md(dt.date.fromisoformat(d))] for d in ds)) * 7 / len(ds)

st.subheader(f"{reg}: what followed in the {len(an)} closest years")
k = st.columns(4)
for c, lab in zip(k, wk):
    v = an[lab]
    pos = float((v > 0).mean() * 100)
    c.metric(f"{lab} anomaly", f"{v.mean():+.0f} {M}", f"{pos:.0f}% of analogs {WORD[0]}", delta_color="off")
st.caption(f"Anomaly = degree-days minus the 1991-2020 normal for those days. Positive means {WORD[0]} than normal. "
           f"Base rate: across all {len(base)} years, {float((base['Wk3'] > 0).mean() * 100):.0f}% were {WORD[0]} than normal in week 3 (it should be near 50%).")

rows = []
for _, r in an.iterrows():
    d = {"Year": int(r.Year), "Matched around": r.Center[5:], "Match score": r.Score}
    for lab in wk:
        d[lab] = r[lab]
    d["Wk3-6"] = r["Wk3-6"]
    rows.append(d)
mean_row = {"Year": "Analog mean", "Matched around": "", "Match score": None, **{lab: float(an[lab].mean()) for lab in wk}, "Wk3-6": float(an["Wk3-6"].mean())}
rows.append(mean_row)
rows.append({"Year": "Range low", "Matched around": "", "Match score": None, **{lab: float(an[lab].min()) for lab in wk}, "Wk3-6": float(an["Wk3-6"].min())})
rows.append({"Year": "Range high", "Matched around": "", "Match score": None, **{lab: float(an[lab].max()) for lab in wk}, "Wk3-6": float(an["Wk3-6"].max())})
if mod:
    rows.append({"Year": "Models now", "Matched around": "", "Match score": None, **{lab: mod.get(lab) for lab in wk}, "Wk3-6": None})
df = pd.DataFrame(rows)
df["Year"] = df["Year"].astype(str)
fm = {"Match score": "{:.2f}", **{lab: "{:+.0f}" for lab in wk}, "Wk3-6": "{:+.0f}"}
st.dataframe(df.style.format(fm, na_rep=""), hide_index=True, use_container_width=True)
st.caption("Match score = weighted blend of the gaps in each ingredient, each scaled so 1 is a typical year-to-year difference (lower = closer). Models-now row covers only the weeks the blend reaches (EC 46d / GEFS / GEPS).")

with st.expander("Why they matched", expanded=True):
    fn = list(R["feat_now"])
    now_row = {"Year": "Now", "Score": None, **{AN.COMPONENT_LABEL[k]: None for k in used}, **{n: R["feat_now"][n] for n in fn}}
    wr = [now_row]
    for _, r in an.iterrows():
        wr.append({"Year": str(int(r.Year)), "Score": r.Score, **{AN.COMPONENT_LABEL[k]: r["comp"].get(k) for k in used}, **{n: r["feat"].get(n) for n in fn}})
    wdf = pd.DataFrame(wr)
    wf = {"Score": "{:.2f}", **{AN.COMPONENT_LABEL[k]: "{:.2f}" for k in used}, **{n: ("{:+.1f}" if ("ONI" in n or "past" in n or "fcst" in n) else "{:.1f}") for n in fn}}
    st.dataframe(wdf.style.format(wf, na_rep=""), hide_index=True, use_container_width=True)
    st.caption("Component columns are gaps (0 = identical to now, about 1 = a typical year-to-year difference). Feature columns are the actual values: AO / NAO / PNA means over the past window and over the forecast window, "
               "ONI for the matching month, and trailing 30-day snowfall and precipitation totals in inches.")

# ---- chart: cumulative anomaly path
st.subheader("Paths")
n_obs_, n_fc = R["n_obs"], R["n_fc"]
x = list(range(-n_obs_, AN.HORIZON))
f = go.Figure()
paths = []
for _, r in an.iterrows():
    p = np.cumsum(np.nan_to_num(r.Path))
    paths.append(p)
    f.add_trace(go.Scatter(x=x, y=p, mode="lines", line=dict(width=1), opacity=0.45, name=str(int(r.Year)), hovertemplate=f"{int(r.Year)}: " + "%{y:.0f}<extra></extra>"))
if paths:
    f.add_trace(go.Scatter(x=x, y=np.mean(paths, axis=0), mode="lines", line=dict(width=4, dash="dash", color="#f0a35e"), name="Analog mean"))
cur = np.cumsum(R["cur"].values)
f.add_trace(go.Scatter(x=list(range(-n_obs_, n_fc)), y=cur, mode="lines", line=dict(width=5, color="#ffffff"), name="Now (obs + forecast)"))
f.add_vline(x=0, line_dash="dot", line_color="#cfd8dc")
f.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22), xaxis_title="Days from today", yaxis_title=f"Cumulative {M} anomaly")
st.plotly_chart(f, use_container_width=True)
st.caption(f"Each line adds up daily anomalies from {n_obs_} days ago. Lines that bend upward ran {WORD[0]} than normal. The white line stops where the forecast stops; everything to its right is what the analog years did next.")

# ---- bars: outcome by analog
bf = go.Figure()
bf.add_trace(go.Bar(x=[str(int(y)) for y in an.Year], y=an["Wk3-6"], marker_color=["#4c9be8" if (v > 0) == (col == "hdd") else "#ef553b" for v in an["Wk3-6"]]))
bf.add_hline(y=0, line_color="#cfd8dc")
bf.update_layout(template="plotly_dark", height=260, margin=dict(l=10, r=10, t=30, b=10), title=f"Weeks 3-6 total anomaly by analog year ({M})", yaxis_title=f"{M} vs normal")
bf.update_xaxes(type="category")
st.plotly_chart(bf, use_container_width=True)

st.caption("Limits: even with the extra ingredients this is regional surface weather plus a few indices (no stratosphere, MJO, sea-ice or full pressure maps). "
           "A handful of analogs is a small sample, and the climate has warmed since 1991. The spread across analogs matters more than their mean. If they disagree with each other, they aren't telling you much.")
