import datetime as dt
import numpy as np, pandas as pd, streamlit as st
import streamlit.components.v1 as components
from ddd import core as C, runs as R, ui

st.set_page_config(page_title="Summary", page_icon="🖨️", layout="wide")
ui.theme()
st.markdown("""<style>
@media print{
 [data-testid=stSidebar],[data-testid=stHeader],[data-testid=stToolbar],[data-testid=stBottom],.no-print,iframe{display:none!important}
 html,body,.stApp,[data-testid=stAppViewContainer]{background:#fff!important;color:#111!important}
 *{color:#111!important;box-shadow:none!important}
 [data-testid=stMetric]{background:#fff!important;border:1px solid #bbb!important}
 .block-container{max-width:100%!important;padding:0!important}
}</style>""", unsafe_allow_html=True)

T, regs = C.today_est(), list(C.REG)
snaps = C.list_snaps()
st.title("🖨️ Degree-day summary")
if not snaps:
    st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    st.stop()
cur = snaps[-1]
LAB = {k: v[0] for k, v in C.MODELS.items()}


@st.cache_data(ttl=600)
def load(n):
    s = C.load_snap(n)
    return {r: C.blend_daily(C.snap_models(s, r), s["start"]) for r in regs}


@st.cache_data(ttl=86400)
def norm(r):
    return C.fetch_norm(r)


@st.cache_data(ttl=600)
def store():
    return R.run_store_multi(regs)


@st.cache_data(ttl=3600)
def events(r):
    return C.fetch_events(r)


blends, S = load(cur), store()
hrs = st.segmented_control("Compare latest run with the run from", ["12h", "24h"], default="24h", key="h") or "24h"
H = int(hrs[:-1])
nrm = st.segmented_control("Normal", ["30Y", "10Y"], default="30Y", key="nrm") or "30Y"
NW = 0 if nrm == "30Y" else 1


def nsum(nm, dates, which, col):
    if not nm:
        return None
    i = (0 if col == "hdd" else 1) + 2 * which
    v = [nm.get(d[5:], [np.nan] * 4)[i] for d in dates]
    return None if np.isnan(v).any() else float(sum(v))


def fmt(v, f="{:+.0f}"):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def build(col):
    rows = []
    for r in regs:
        b = blends[r]
        if b.empty:
            continue
        b = b[b.index >= T.isoformat()]
        d1, d2, d3 = list(b.index[:7]), list(b.index[7:14]), list(b.index[14:35])
        nm = norm(r)
        cr, pr, _ = R.pair(r, H, S.get(r, {}))
        bc = C.blend_daily({k: (v, {}) for k, v in cr.items()}, T.isoformat()) if cr else None
        bp = C.blend_daily({k: (v, {}) for k, v in pr.items()}, T.isoformat()) if pr else None
        d14 = list(b.index[:14])
        rev = R.rev_strict(bc, bp, d14, col) if bc is not None and bp is not None else None
        n1 = nsum(nm, d1, NW, col)
        n2 = nsum(nm, d2, NW, col)
        n3 = nsum(nm, d3, NW, col)
        t1, t2, t3 = b.loc[d1, col].sum(), b.loc[d2, col].sum(), b.loc[d3, col].sum() if d3 else np.nan
        rows.append({"Region": r, "Wk1 total": t1, f"Wk1 vs {nrm}": None if n1 is None else t1 - n1,
                     "Wk2 total": t2, f"Wk2 vs {nrm}": None if n2 is None else t2 - n2,
                     "Wk3-5 total": t3, f"Wk3-5 vs {nrm}": None if n3 is None or not d3 else t3 - n3,
                     f"D1-14 chg vs {H}h-ago run": rev})
    return pd.DataFrame(rows)


tabs = {"HDD": build("hdd"), "CDD": build("cdd")}
st.caption(f"As of {T:%A %b %d, %Y} · snapshot {cur[:10]} {cur[11:13]}:{cur[13:]}Z · blend of all available models · weeks start today (Wk1 = days 1-7)")

for k, df in tabs.items():
    st.subheader(f"{k} by region")
    if df.empty:
        st.write("No data.")
        continue
    st.dataframe(df.style.format({c: "{:+.0f}" if ("vs" in c or "chg" in c) else "{:.0f}" for c in df.columns if c != "Region"}, na_rep="n/a"),
                 hide_index=True, use_container_width=True)


# ---------------- ensemble spread, P10/P90 and outlier members ----------------
ENSM = ["ecens", "aifs", "gefs", "geps"]
SEAS_M = "ec46"


@st.cache_data(ttl=3600, show_spinner=False)
def ens_raw(reg, mk, start_iso):
    _, days, kind, mid = C.MODELS[mk]
    pts = C.REG[reg]["pts"]
    base = dict(C._loc(pts), temperature_unit="fahrenheit", timezone=C.TZ)
    end = (dt.date.fromisoformat(start_iso) + dt.timedelta(days=days - 1)).isoformat()
    if kind == "seas":
        q = dict(base, daily="temperature_2m_max,temperature_2m_min")
        try:
            raw = C.get(C.SEAS, dict(q, start_date=start_iso, end_date=end))
        except Exception:
            raw = C.get(C.SEAS, dict(q, forecast_days=days))
    else:
        raw = C.get(C.ENS, dict(base, daily="temperature_2m_mean", start_date=start_iso, end_date=end, models=mid))
    times, mem = C.members(raw, [p[2] for p in pts])
    return list(times), mem


def get_ens(reg, mks):
    out = {}
    for mk in mks:
        try:
            t, m = ens_raw(reg, mk, T.isoformat())
            if len(t) and len(m):
                out[mk] = (t, m)
        except Exception:
            pass
    return out


def wpct(v, w, q):
    o = np.argsort(v)
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    cw = (np.cumsum(w) - w / 2) / w.sum()
    return float(np.interp(q / 100, cw, v))


def week_members(mem, a, b):
    sub = mem[:, a:b]
    if sub.shape[1] < b - a:
        return None
    sub = sub[~np.isnan(sub).any(1)]
    if len(sub) < 5:
        return None
    return dict(H=np.clip(65 - sub, 0, None).sum(1), C=np.clip(sub - 65, 0, None).sum(1), Tm=sub.mean(1), idx=np.where(~np.isnan(mem[:, a:b]).any(1))[0])


def analyse(E, nweeks=5):
    """Per week: pooled (each model equal weight) P10/mean/P90 plus per-model outlier shares."""
    res = {}
    for w in range(1, nweeks + 1):
        a, b = (w - 1) * 7, w * 7
        parts = {mk: week_members(m, a, b) for mk, (t, m) in E.items()}
        parts = {k: v for k, v in parts.items() if v}
        if not parts:
            continue
        dates = list(max((E[k][0] for k in parts), key=len)[a:b])
        wt = np.concatenate([np.full(len(v["Tm"]), 1 / len(v["Tm"])) for v in parts.values()])
        cat = lambda f: np.concatenate([v[f] for v in parts.values()])
        Tm, Hh, Cc = cat("Tm"), cat("H"), cat("C")
        r = dict(dates=dates, models=list(parts), Tm_p10=wpct(Tm, wt, 10), Tm_p90=wpct(Tm, wt, 90), Tm_mean=float(np.average(Tm, weights=wt)),
                 H_mean=float(np.average(Hh, weights=wt)), H10=wpct(Hh, wt, 10), H90=wpct(Hh, wt, 90),
                 C_mean=float(np.average(Cc, weights=wt)), C10=wpct(Cc, wt, 10), C90=wpct(Cc, wt, 90), per={})
        for mk, v in parts.items():
            n = len(v["Tm"])
            r["per"][mk] = dict(n=n, cold=float((v["Tm"] <= r["Tm_p10"]).mean() * 100), warm=float((v["Tm"] >= r["Tm_p90"]).mean() * 100),
                                coldest=float(v["Tm"].min() - v["Tm"].mean()), warmest=float(v["Tm"].max() - v["Tm"].mean()),
                                mean=float(v["Tm"].mean()), sd=float(v["Tm"].std()), H=float(v["H"].mean()), C=float(v["C"].mean()),
                                H10=float(np.percentile(v["H"], 10)), H90=float(np.percentile(v["H"], 90)),
                                C10=float(np.percentile(v["C"], 10)), C90=float(np.percentile(v["C"], 90)))
        res[w] = r
    return res


def flags(res, reg):
    out = []
    for w, r in res.items():
        for mk, p in r["per"].items():
            lab = C.MODELS[mk][0]
            if p["n"] < 10:
                continue
            if p["cold"] >= 20:
                out.append((p["cold"], "cold", f"**Wk{w} {lab}**: {p['cold']:.0f}% of members are in the cold tail (10% expected); coldest member {p['coldest']:+.1f}°F vs its own mean. "
                            f"Cold tail is fat, so later runs could trend colder."))
            if p["warm"] >= 20:
                out.append((p["warm"], "warm", f"**Wk{w} {lab}**: {p['warm']:.0f}% of members are in the warm tail (10% expected); warmest member {p['warmest']:+.1f}°F vs its own mean. "
                            f"Warm tail is fat, so later runs could trend warmer."))
        # lone extreme members
        for mk, p in r["per"].items():
            if p["n"] >= 10 and p["sd"] > 0:
                if -p["coldest"] / p["sd"] >= 3.2 and -p["coldest"] >= 6 and p["cold"] < 20:
                    out.append((p["cold"] + 5, "cold", f"**Wk{w} {C.MODELS[mk][0]}**: one cold outlier member, {p['coldest']:+.1f}°F vs mean ({-p['coldest'] / p['sd']:.1f}σ)."))
                if p["warmest"] / p["sd"] >= 3.2 and p["warmest"] >= 6 and p["warm"] < 20:
                    out.append((p["warm"] + 5, "warm", f"**Wk{w} {C.MODELS[mk][0]}**: one warm outlier member, {p['warmest']:+.1f}°F vs mean ({p['warmest'] / p['sd']:.1f}σ)."))
        # model disagreement
        means = {mk: p["mean"] for mk, p in r["per"].items() if p["n"] >= 10}
        if len(means) >= 2:
            lo, hi = min(means, key=means.get), max(means, key=means.get)
            if means[hi] - means[lo] >= 3:
                out.append((means[hi] - means[lo], "split", f"**Wk{w} model split**: {C.MODELS[hi][0]} is {means[hi] - means[lo]:.1f}°F warmer than {C.MODELS[lo][0]} on the weekly mean; "
                            f"the next runs will likely close the gap toward one side."))
    out.sort(key=lambda x: -x[0])
    return out


st.divider()
st.header("Ensemble spread & outlier risk")
cs1, cs2 = st.columns([3, 1])
reg = cs1.pills("Region", regs, default="PJM RTO", key="er", label_visibility="collapsed") or "PJM RTO"
mtr = cs2.segmented_control("Metric", ["HDD", "CDD"], default="HDD" if T.month in (10, 11, 12, 1, 2, 3, 4) else "CDD", key="em", label_visibility="collapsed") or "HDD"
mc = mtr[0]  # "H" or "C"
with st.spinner("Loading ensemble members…"):
    E = get_ens(reg, ENSM + [SEAS_M])
if not E:
    st.warning("Ensemble data isn't reachable right now (Open-Meteo may be rate limiting). Try again in a minute.")
    res, flg = {}, []
else:
    res = analyse(E)
    flg = flags(res, reg)
nm_r = norm(reg)

wrows = []
for w, r in res.items():
    nv = nsum(nm_r, r["dates"], NW, mtr.lower())
    mean, p10, p90 = r[mc + "_mean"], r[mc + "10"], r[mc + "90"]
    wrows.append({"Week": f"Wk{w} ({r['dates'][0][5:]} to {r['dates'][-1][5:]})", "Models": ", ".join(C.MODELS[k][0] for k in r["models"]),
                  "P10": p10, "Mean": mean, "P90": p90, f"Normal ({nrm})": nv, f"Mean vs {nrm}": None if nv is None else mean - nv,
                  "P10 vs normal": None if nv is None else p10 - nv, "P90 vs normal": None if nv is None else p90 - nv})
wdf = pd.DataFrame(wrows)
st.subheader(f"{reg}: {mtr} weekly range, all ensemble members")
if len(wdf):
    st.dataframe(wdf.style.format({c: "{:.0f}" for c in ["P10", "Mean", "P90", f"Normal ({nrm})"]} | {c: "{:+.0f}" for c in [f"Mean vs {nrm}", "P10 vs normal", "P90 vs normal"]}, na_rep="n/a"),
                 hide_index=True, use_container_width=True)
    st.caption("Members from every available ensemble pooled with each model weighted equally. P10 and P90 are the 10th and 90th percentile of weekly degree-day totals "
               "(90% of members fall between them for a typical week).")

# fan chart: daily degree days, outlier members
import plotly.graph_objects as go
dm = {}
for mk in ENSM:
    if mk in E:
        t, m = E[mk]
        if m.shape[1] >= 15:
            dm[mk] = (t[:15], m[:, :15])
if dm:
    t15 = next(iter(dm.values()))[0]
    series, wts, tags = [], [], []
    for mk, (t, m) in dm.items():
        dd = np.clip(65 - m, 0, None) if mc == "H" else np.clip(m - 65, 0, None)
        ok = ~np.isnan(dd).any(1)
        dd = dd[ok]
        series.append(dd)
        wts.append(np.full(len(dd), 1 / max(len(dd), 1)))
        tags += [(mk, int(i)) for i in np.where(ok)[0]]
    Z, Wt = np.vstack(series), np.concatenate(wts)
    xs = pd.to_datetime(t15)
    p10 = [wpct(Z[:, j], Wt, 10) for j in range(15)]
    p90 = [wpct(Z[:, j], Wt, 90) for j in range(15)]
    mean = [float(np.average(Z[:, j], weights=Wt)) for j in range(15)]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=xs, y=p10, line=dict(width=0), fill="tonexty", fillcolor="rgba(148,163,184,.25)", name="P10-P90")
    tot = Z.sum(1)
    hi_c = "#38bdf8" if mc == "H" else "#ef4444"
    lo_c = "#fb923c" if mc == "H" else "#38bdf8"
    for rank, i in enumerate(np.argsort(-tot)[:3]):
        fig.add_scatter(x=xs, y=Z[i], mode="lines", line=dict(color=hi_c, width=1.3, dash="dot"), name=f"{'Coldest' if mc == 'H' else 'Hottest'} members" if rank == 0 else None,
                        showlegend=rank == 0, legendgroup="hi", hovertemplate=f"{C.MODELS[tags[i][0]][0]} #{tags[i][1]}<br>%{{x|%b %d}}: %{{y:.0f}}<extra></extra>")
    for rank, i in enumerate(np.argsort(tot)[:3]):
        fig.add_scatter(x=xs, y=Z[i], mode="lines", line=dict(color=lo_c, width=1.3, dash="dot"), name=f"{'Warmest' if mc == 'H' else 'Coolest'} members" if rank == 0 else None,
                        showlegend=rank == 0, legendgroup="lo", hovertemplate=f"{C.MODELS[tags[i][0]][0]} #{tags[i][1]}<br>%{{x|%b %d}}: %{{y:.0f}}<extra></extra>")
    fig.add_scatter(x=xs, y=mean, name="Ensemble mean", line=dict(color="white", width=3))
    if nm_r:
        fig.add_scatter(x=xs, y=[nm_r.get(d[5:], [np.nan] * 4)[(0 if mc == "H" else 1) + 2 * NW] for d in t15], name=f"{nrm} normal", line=dict(color="#facc15", dash="dash"))
    fig.update_layout(height=380, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.22), yaxis_title=f"{mtr} per day", hovermode="x unified")
    fig.update_xaxes(tickformat="%a %b %d", dtick=2 * 86400000, tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Next 15 days, every ensemble member pooled. Dotted lines are the three most extreme individual members at each end, which show how far a future run could swing.")

# outlier summary
st.subheader("Outlier & risk-shift read")
if flg:
    for sc, kind, txt in flg[:8]:
        st.markdown(("🔵 " if kind == "cold" else "🔴 " if kind == "warm" else "🟣 ") + txt)
else:
    st.write("No model shows an unusually fat cold or warm tail right now; members are clustered around the means.")
if res:
    prow = []
    for w, r in res.items():
        for mk, p in r["per"].items():
            prow.append({"Week": f"Wk{w}", "Model": C.MODELS[mk][0], "Members": p["n"], f"{mtr} P10": p[mc + "10"], f"{mtr} mean": p[mc], f"{mtr} P90": p[mc + "90"],
                         "Cold tail %": p["cold"], "Warm tail %": p["warm"], "Coldest vs mean °F": p["coldest"], "Warmest vs mean °F": p["warmest"]})
    pdf = pd.DataFrame(prow)
    with st.expander("Per-model detail (P10/P90 and tails)"):
        st.dataframe(pdf.style.format({f"{mtr} P10": "{:.0f}", f"{mtr} mean": "{:.0f}", f"{mtr} P90": "{:.0f}", "Cold tail %": "{:.0f}", "Warm tail %": "{:.0f}",
                                       "Coldest vs mean °F": "{:+.1f}", "Warmest vs mean °F": "{:+.1f}"}), hide_index=True, use_container_width=True)
        st.caption("Cold/warm tail % = share of that model's members below the pooled 10th / above the pooled 90th percentile weekly mean temperature. About 10% is normal; "
                   "20%+ means that model's spread is skewed and the blended forecast could shift that way.")

# all-region P10/P90 scan
st.subheader("All regions: P10 / P90 (GEFS + EC ENS)")
scan_on = st.toggle("Run all-region scan (about 14 data calls, cached for an hour)", value=True)
scan = pd.DataFrame()
if scan_on:
    rows = []
    with st.spinner("Scanning regions…"):
        for r_ in regs:
            Er = get_ens(r_, ["ecens", "gefs"])
            if not Er:
                continue
            rr = analyse(Er, 2)
            nmr = norm(r_)
            row = {"Region": r_}
            for w in (1, 2):
                if w not in rr:
                    continue
                for k in ("HDD", "CDD"):
                    kk = k[0]
                    row[f"Wk{w} {k} P10"] = rr[w][kk + "10"]
                    row[f"Wk{w} {k} mean"] = rr[w][kk + "_mean"]
                    row[f"Wk{w} {k} P90"] = rr[w][kk + "90"]
            fl = flags(rr, r_)
            row["Skew flag"] = ("cold" if any(f[1] == "cold" for f in fl) else "") + (" warm" if any(f[1] == "warm" for f in fl) else "")
            rows.append(row)
    scan = pd.DataFrame(rows)
    if len(scan):
        st.dataframe(scan.style.format({c: "{:.0f}" for c in scan.columns if c not in ("Region", "Skew flag")}, na_rep="n/a"), hide_index=True, use_container_width=True)
        st.caption("Weekly degree-day totals starting today. 'Skew flag' = a model has 20%+ of members in the cold / warm tail that week.")

# risk flags
st.subheader("Weather risks, next 16 days")
risk = []
for r in regs:
    try:
        fx, al = events(r)
    except Exception:
        continue
    fl = C.flag_days(fx)
    if len(fl):
        risk.append({"Region": r, "Days flagged": len(fl), "First": fl.iloc[0]["Date"], "Detail": "; ".join(f"{a} {b}" for a, b in zip(fl.Date[:3], fl.Risk[:3])),
                     "NWS alerts": len(al)})
    elif len(al):
        risk.append({"Region": r, "Days flagged": 0, "First": "", "Detail": "", "NWS alerts": len(al)})
if risk:
    st.dataframe(pd.DataFrame(risk), hide_index=True, use_container_width=True)
else:
    st.write("No flagged weather risks.")

st.caption("Totals are degree-days (base 65°F) summed over the period. 'vs 30Y/10Y' = forecast minus that normal. 'chg' = latest runs minus the same models' runs "
           f"initialised {H}h earlier, same valid dates (n/a if that run isn't saved yet). Not investment advice.")


def html_doc():
    css = ("body{font-family:Arial,sans-serif;margin:24px;color:#111}h1{font-size:20px}h2{font-size:15px;margin:18px 0 6px}"
           "table{border-collapse:collapse;width:100%;font-size:11px}th,td{border:1px solid #bbb;padding:3px 5px;text-align:right}"
           "th:first-child,td:first-child{text-align:left}th{background:#eee}p,li{font-size:11px;color:#333}")
    clean = lambda t: t.replace("**", "")
    out = [f"<html><head><meta charset='utf-8'><title>Degree-day summary</title><style>{css}</style></head><body>",
           f"<h1>Degree-day summary - {T:%a %b %d, %Y}</h1><p>Snapshot {cur[:10]} {cur[11:13]}:{cur[13:]}Z. Blend of available models. Wk1 = days 1-7. Normal = {nrm}.</p>"]
    for k, df in tabs.items():
        out.append(f"<h2>{k} by region</h2>" + df.to_html(index=False, na_rep="n/a", float_format=lambda v: f"{v:.0f}", border=0))
    if len(wdf):
        out.append(f"<h2>{reg}: {mtr} weekly P10 / mean / P90 (ensemble members)</h2>" + wdf.drop(columns=["Models"]).to_html(index=False, na_rep="n/a", float_format=lambda v: f"{v:.0f}", border=0))
    if flg:
        out.append("<h2>Outlier and risk-shift read</h2><ul>" + "".join(f"<li>{clean(t)}</li>" for _, _, t in flg[:8]) + "</ul>")
    if len(scan):
        out.append("<h2>All regions: P10 / mean / P90</h2>" + scan.to_html(index=False, na_rep="n/a", float_format=lambda v: f"{v:.0f}", border=0))
    if risk:
        out.append("<h2>Weather risks, next 16 days</h2>" + pd.DataFrame(risk).to_html(index=False, border=0))
    out.append(f"<p>Degree-days base 65F. chg = latest runs minus runs {H}h earlier, same valid dates. Not investment advice.</p></body></html>")
    return "".join(out)


c1, c2 = st.columns(2)
c1.download_button("⬇️ Download printable page (HTML)", html_doc(), file_name=f"degree-day-summary-{T}.html", mime="text/html", use_container_width=True)
with c2:
    components.html("<button onclick='window.parent.print()' style='width:100%;padding:9px;border-radius:10px;border:1px solid #2a3d63;"
                    "background:#14213a;color:#fff;font-size:15px;cursor:pointer'>🖨️ Print this page</button>", height=48)
