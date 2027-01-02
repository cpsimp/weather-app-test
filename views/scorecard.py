import datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from ddd import core as C, score as SC, ui, data as D

T = C.today_est()
st.title("🎯 Scorecard")
reg, col, mode = ui.controls()
M = col.upper()
sc = D.score()
if not sc:
    st.info("The scorecard is built by the model-snapshot job after each run. It will appear after the next run (it needs the updated snapshot.py in the repo).")
    st.stop()

stats = sc["stats"].get(mode, {}).get(reg, {})
if not stats:
    st.info("No verified forecasts for this region yet.")
    st.stop()
fi = 1 if col == "hdd" else 4  # index of the bias field; MAE is +1, RMSE is +2
LAB = {mk: C.MODELS[mk][0] for mk in C.MODELS} | {"blend": "Blend (standard)"}
n_ver = max((v[0] for m in stats.values() for v in m.values()), default=0)
k = st.columns(3)
k[0].metric("Snapshots scored", sc["n_snaps"], f"{sc['first']} to {sc['last']}", delta_color="off")
k[1].metric("Largest sample in one cell", n_ver, "forecast-days", delta_color="off")
k[2].metric("Minimum to move a weight", sc["min_n"], "forecast-days per model and week", delta_color="off")
st.caption("Each saved forecast day is compared with what was observed (city temperatures, converted to degree-days the same way). Lead week 1 = days 0-6 ahead. "
           "Only days that have already happened can be scored, so long leads fill in slowly.")

if (T - dt.date.fromisoformat(sc["T"])).days > 1:
    st.warning(f"Last scored on {sc['T']}. Newer forecasts are not counted yet (see Status).")

sec = st.segmented_control("View", ["Model skill", "Blend weights", "Backtest"], default="Model skill", key="sc_sec", label_visibility="collapsed") or "Model skill"

# ---------------------------------------------------------------- model skill
if sec == "Model skill":
    st.subheader(f"{reg}: forecast error, {M} per day")
    metric = st.segmented_control("Show", ["Mean abs error", "Bias", "RMSE", "Samples"], default="Mean abs error", key="sc_m") or "Mean abs error"
    off = {"Mean abs error": fi + 1, "Bias": fi, "RMSE": fi + 2, "Samples": 0}[metric]
    rows = []
    for mk, wk in stats.items():
        r = {"Model": LAB.get(mk, mk)}
        for w in range(1, 7):
            v = wk.get(str(w))
            r[f"Wk{w}"] = None if not v else v[off]
        rows.append(r)
    df = pd.DataFrame(rows)
    wcols = [c for c in df.columns if c.startswith("Wk")]
    df = df[df[wcols].notna().any(axis=1)]
    if metric == "Samples":
        st.dataframe(df.style.format({c: "{:.0f}" for c in wcols}, na_rep="–"), hide_index=True, width="stretch")
    else:
        fmt = "{:+.2f}" if metric == "Bias" else "{:.2f}"
        sty = df.style.format({c: fmt for c in wcols}, na_rep="–")
        if metric != "Bias":
            sty = sty.highlight_min(subset=wcols, color="rgba(60,170,110,.35)", axis=0)
        st.dataframe(sty, hide_index=True, width="stretch")
    st.caption({"Mean abs error": "Average miss in degree-days per day; smaller is better. Green = best model that week.",
                "Bias": "Forecast minus observed. Positive = the model ran too " + ("cold" if col == "hdd" else "hot") + " (too many degree-days), negative = too " + ("warm" if col == "hdd" else "cool") + ".",
                "RMSE": "Like mean abs error but punishes big misses more.", "Samples": "Number of forecast-days behind each cell. Small samples are noisy."}[metric])
    # chart
    f = go.Figure()
    for mk, wk in stats.items():
        ys = [wk[str(w)][fi + 1] if str(w) in wk and wk[str(w)][0] >= 10 else None for w in range(1, 7)]
        if any(y is not None for y in ys):
            f.add_trace(go.Scatter(x=[f"Wk{w}" for w in range(1, 7)], y=ys, mode="lines+markers", name=LAB.get(mk, mk), line=dict(width=4 if mk == "blend" else 2, dash="dot" if mk == "blend" else "solid")))
    f.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=30, b=10), title=f"Mean abs error by lead week ({M}/day)", legend=dict(orientation="h", y=-0.25))
    f.update_xaxes(type="category")
    st.plotly_chart(f, width="stretch")
    # plain-language read
    notes = []
    for mk, wk in stats.items():
        if mk == "blend":
            continue
        for w in (1, 2, 3):
            v = wk.get(str(w))
            if v and v[0] >= sc["min_n"] and abs(v[fi]) >= 0.5:
                notes.append((abs(v[fi]), f"**{LAB[mk]}** has run {abs(v[fi]):.1f} {M}/day too {('cold' if v[fi] > 0 else 'warm') if col == 'hdd' else ('hot' if v[fi] > 0 else 'cool')} in week {w} (n={int(v[0])})."))
    if notes:
        st.markdown("**Largest biases so far**")
        for _, t_ in sorted(notes, reverse=True)[:4]:
            st.markdown("- " + t_)
    else:
        st.caption("No model has a bias of 0.5 DD/day or more with enough samples yet.")

# ---------------------------------------------------------------- blend weights
if sec == "Blend weights":
    st.subheader(f"{reg}: standard vs skill-tuned weights")
    Wm = sc["weights"].get(mode, {}).get(reg, {})
    rows = []
    for w in range(1, 7):
        std_t = sum(C.WT[w].values())
        for mk in C.WT[w]:
            sw = Wm.get(str(w), {}).get(mk, C.WT[w][mk] / std_t)
            n_ = stats.get(mk, {}).get(str(w), [0])[0]
            rows.append({"Week": f"Wk{w}", "Model": C.MODELS[mk][0], "Standard": C.WT[w][mk] / std_t * 100, "Skill-tuned": sw * 100, "Change": (sw - C.WT[w][mk] / std_t) * 100, "Samples": n_})
    wd = pd.DataFrame(rows)
    wk_sel = st.segmented_control("Week", [f"Wk{w}" for w in range(1, 7)], default="Wk1", key="sc_wk") or "Wk1"
    st.dataframe(wd[wd.Week == wk_sel].drop(columns="Week").style.format({"Standard": "{:.0f}%", "Skill-tuned": "{:.0f}%", "Change": "{:+.0f} pts", "Samples": "{:.0f}"}), hide_index=True, width="stretch")
    st.caption(f"Skill-tuned = half the standard weight plus half a weight proportional to 1 / mean-squared-error, only for models with {sc['min_n']}+ scored days that week. "
               "Until a model has enough samples its weight stays standard, so early on the two columns match.")
    # current forecast under both
    try:
        snaps = C.list_snaps()
        mm, bs = D.snap_models(snaps[-1], reg, mode)
        bw = SC.blend_w(mm, D.snap_start(snaps[-1]), Wm)
        bs, bw = bs[bs.index >= T.isoformat()], bw[bw.index >= T.isoformat()]
        out = []
        for lab, a, b in (("Next 7d", 0, 7), ("Days 8-14", 7, 14), ("Days 15-28", 14, 28)):
            ds = list(bs.index[a:b])
            if len(ds) >= 5 and all(d in bw.index for d in ds):
                s_, k_ = float(bs.loc[ds, col].sum()), float(bw.loc[ds, col].sum())
                out.append({"Period": lab, "Standard": s_, "Skill-tuned": k_, "Difference": k_ - s_})
        if out:
            st.markdown(f"**Latest forecast, total {M}**")
            st.dataframe(pd.DataFrame(out).style.format({"Standard": "{:.0f}", "Skill-tuned": "{:.0f}", "Difference": "{:+.1f}"}), hide_index=True, width="stretch")
            st.caption("Use the Skill-tuned switch on Today to see the whole outlook with these weights.")
    except Exception as e:
        st.caption(f"Comparison unavailable: {str(e)[:80]}")

# ---------------------------------------------------------------- backtest
if sec == "Backtest":
    st.subheader(f"{reg}: would skill weights have helped?")
    bt = (sc.get("backtest") or {}).get(mode, {}).get(reg, {})
    if not bt:
        st.info("Not enough history yet. The backtest needs about 20 saved snapshots (around 5 days) and scores weights learned on the older 60% against the newer 40%.")
    else:
        rows = []
        for w in range(1, 7):
            v = bt.get(str(w))
            if v:
                i = 0 if col == "hdd" else 1
                s_, k_ = v["standard"][i], v["skill"][i]
                rows.append({"Lead": f"Wk{w}", "Samples": v["n"], "Standard MAE": s_, "Skill-tuned MAE": k_, "Improvement": (s_ - k_) / s_ * 100 if s_ else None})
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"Samples": "{:.0f}", "Standard MAE": "{:.2f}", "Skill-tuned MAE": "{:.2f}", "Improvement": "{:+.1f}%"}, na_rep="n/a"), hide_index=True, width="stretch")
        sp = sc.get("split") or {}
        if sp:
            st.caption(f"Weights learned on snapshots {sp['train'][0]} to {sp['train'][1]}, scored on {sp['test'][0]} to {sp['test'][1]} (out of sample). "
                       "Positive improvement = the skill-tuned blend missed by less. Short windows are noisy: treat this as a sanity check, not proof.")
