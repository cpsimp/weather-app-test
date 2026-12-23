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
        n1 = nsum(nm, d1, 0, col)
        n2 = nsum(nm, d2, 0, col)
        n3 = nsum(nm, d3, 0, col)
        t1, t2, t3 = b.loc[d1, col].sum(), b.loc[d2, col].sum(), b.loc[d3, col].sum() if d3 else np.nan
        rows.append({"Region": r, "Wk1 total": t1, "Wk1 vs 30Y": None if n1 is None else t1 - n1,
                     "Wk2 total": t2, "Wk2 vs 30Y": None if n2 is None else t2 - n2,
                     "Wk3-5 total": t3, "Wk3-5 vs 30Y": None if n3 is None or not d3 else t3 - n3,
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

st.caption("Totals are degree-days (base 65°F) summed over the period. 'vs 30Y' = forecast minus the 1991-2020 normal. 'chg' = latest runs minus the same models' runs "
           f"initialised {H}h earlier, same valid dates (n/a if that run isn't saved yet). Not investment advice.")

# printable standalone HTML (works on a phone: download, open, share/print)
def html_doc():
    css = ("body{font-family:Arial,sans-serif;margin:24px;color:#111}h1{font-size:20px}h2{font-size:15px;margin:18px 0 6px}"
           "table{border-collapse:collapse;width:100%;font-size:12px}th,td{border:1px solid #bbb;padding:4px 6px;text-align:right}"
           "th:first-child,td:first-child{text-align:left}th{background:#eee}p{font-size:11px;color:#444}")
    out = [f"<html><head><meta charset='utf-8'><title>Degree-day summary</title><style>{css}</style></head><body>",
           f"<h1>Degree-day summary - {T:%a %b %d, %Y}</h1><p>Snapshot {cur[:10]} {cur[11:13]}:{cur[13:]}Z. Blend of available models. Wk1 = days 1-7.</p>"]
    for k, df in tabs.items():
        out.append(f"<h2>{k} by region</h2>")
        out.append(df.to_html(index=False, na_rep="n/a", float_format=lambda v: f"{v:.0f}", border=0))
    if risk:
        out.append("<h2>Weather risks, next 16 days</h2>" + pd.DataFrame(risk).to_html(index=False, border=0))
    out.append(f"<p>Degree-days base 65F. vs 30Y = forecast minus 1991-2020 normal. chg = latest runs minus runs {H}h earlier, same valid dates.</p></body></html>")
    return "".join(out)


c1, c2 = st.columns(2)
c1.download_button("⬇️ Download printable page (HTML)", html_doc(), file_name=f"degree-day-summary-{T}.html", mime="text/html", use_container_width=True)
with c2:
    components.html("<button onclick='window.parent.print()' style='width:100%;padding:9px;border-radius:10px;border:1px solid #2a3d63;"
                    "background:#14213a;color:#fff;font-size:15px;cursor:pointer'>🖨️ Print this page</button>", height=48)
