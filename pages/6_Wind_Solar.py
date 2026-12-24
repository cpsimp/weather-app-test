import datetime as dt
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from ddd import core as C, trader as TR, ui

st.set_page_config(page_title="Wind & Solar", page_icon="🌬️", layout="wide")
ui.theme()
st.title("🌬️ Wind & solar output")
T = C.today_est()
mode = ui.weighting()
zone = st.pills("Zone", list(TR.SITES), default="PJM", label_visibility="collapsed") or "PJM"
Z = TR.SITES[zone]
met = st.segmented_control("Pair with", ["HDD", "CDD"], default="HDD" if T.month in (10, 11, 12, 1, 2, 3, 4) else "CDD", label_visibility="collapsed") or "HDD"
col = met.lower()

with st.expander("Installed capacity (GW, approximate: edit to your own figures)"):
    c1, c2 = st.columns(2)
    capw = c1.number_input("Wind GW", 0.0, 200.0, float(Z["cap"]["wind"]), 0.5, key=f"cw_{zone}")
    caps = c2.number_input("Solar GW", 0.0, 200.0, float(Z["cap"]["solar"]), 0.5, key=f"cs_{zone}")
    st.caption("Defaults are my rough estimates of installed nameplate, not official figures. Capacity factors do not depend on them; they only scale the GW numbers.")


@st.cache_data(ttl=3600, show_spinner="Loading ensemble wind and solar…")
def renew(zn, start_iso):
    out, errs = {}, []
    for mk in ("ecens", "aifs", "gefs"):
        try:
            out[mk] = TR.fetch_renew(zn, mk, dt.date.fromisoformat(start_iso))
        except Exception as e:
            errs.append(f"{C.MODELS[mk][0]}: {str(e)[:60]}")
    return out, errs


parts, errs = renew(zone, T.isoformat())
if not parts:
    st.warning("Wind and solar ensemble data isn't available right now. " + " | ".join(errs))
    st.stop()
st.caption("Models used: " + ", ".join(C.MODELS[k][0] for k in parts) + (f" · skipped: {' | '.join(errs)}" if errs else ""))
wf, sf = TR.cf_frame(parts, "wind"), TR.cf_frame(parts, "solar")


def fan(df, title, color, cap, lowlbl):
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
g1.plotly_chart(fan(wf, "Wind: daily average capacity factor", "#38bdf8", capw, "Calmest member"), use_container_width=True)
g2.plotly_chart(fan(sf, "Solar: daily average capacity factor", "#facc15", caps, "Dimmest member"), use_container_width=True)

# combine with blended degree-days to flag price-relevant days
st.subheader(f"{zone}: weather demand vs renewable supply")
regname = Z["reg"]
bd = pd.DataFrame()
try:
    sn = C.load_snap(C.list_snaps()[-1])
    bd = C.blend_daily(C.snap_models(sn, regname, mode), sn["start"])
except Exception:
    pass
rows = []
for _, r in wf.head(10).iterrows():
    d = r["date"]
    srow = sf[sf.date == d]
    row = {"Date": d[5:], f"Blend {met}": bd.at[d, col] if len(bd) and d in bd.index else None,
           "Wind CF %": r["mean"] * 100, "Wind P10-P90 %": f"{r.p10 * 100:.0f}-{r.p90 * 100:.0f}", "Wind GW": r["mean"] * capw,
           "Solar CF %": float(srow["mean"].iloc[0]) * 100 if len(srow) else None, "Solar GW": float(srow["mean"].iloc[0]) * caps if len(srow) else None}
    dd = row[f"Blend {met}"]
    flag = ""
    if dd is not None and r["mean"] < 0.20:
        if col == "hdd" and dd >= 35:
            flag = "Cold & calm"
        elif col == "cdd" and dd >= 12:
            flag = "Hot & calm"
    row["Flag"] = flag
    rows.append(row)
tbl = pd.DataFrame(rows)
st.dataframe(tbl.style.format({f"Blend {met}": "{:.0f}", "Wind CF %": "{:.0f}", "Wind GW": "{:.1f}", "Solar CF %": "{:.0f}", "Solar GW": "{:.1f}"}, na_rep="n/a"),
             hide_index=True, use_container_width=True)
st.caption("Flag = high weather demand (HDD 35+ or CDD 12+ for the day) together with a mean wind capacity factor under 20%. These cutoffs are rules of thumb: "
           "adjust your own view of what counts as tight. Blend degree-days come from the latest saved snapshot for the selected weighting.")

with st.expander("How this is built, and what to be careful about"):
    st.markdown(f"""
- **Data:** hourly 100 m wind speed and surface solar radiation from every ensemble member of {", ".join(C.MODELS[k][0] for k in parts)} at representative generation areas, not at cities.
- **Wind:** each hour's wind speed goes through a generic turbine curve (cut-in 3 m/s, full output at 12 m/s, cut-out 25 m/s), averaged over the sites below, then averaged over the day.
- **Solar:** capacity factor = radiation / 1000 W/m² x 0.85 performance ratio, averaged over the day including night hours. A daily average CF of 20-25% is a strong summer day.
- **Sites and weights (approximate):** {"; ".join(f"{fuel} " + ", ".join(f"{n} {v[2]}" for n, v in Z[fuel].items()) for fuel in ("wind", "solar"))}.
- **Limits:** grid-scale model winds smooth out local turbulence and terrain, there is no curtailment, icing or outage modelling, and my site weights are guesses. Treat the output as a relative signal (which days look calm or dim), not an absolute generation forecast. Compare against actual ISO wind and solar output before sizing anything.
""")
