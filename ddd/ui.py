"""Shared look & feel. Call ui.theme() right after st.set_page_config on every page."""
import streamlit as st

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button {font-family:'Inter',system-ui,sans-serif}
.block-container{padding:1.2rem 1rem 3rem;max-width:1200px}
header[data-testid=stHeader]{background:transparent}
h1{font-weight:700;letter-spacing:-.02em;font-size:1.7rem!important}
h2,h3{font-weight:600;letter-spacing:-.01em}
[data-testid=stMetric]{background:linear-gradient(145deg,#111c33,#0c1424);border:1px solid #1e2d4a;border-radius:14px;padding:12px 14px;box-shadow:0 2px 12px rgba(0,0,0,.3)}
[data-testid=stMetricLabel]{color:#8fa3bf;font-size:.78rem}
[data-testid=stMetricValue]{font-weight:700}
button[data-baseweb=tab]{padding:8px 14px;border-radius:10px 10px 0 0;font-weight:500}
[data-testid=stDataFrame]{border:1px solid #1e2d4a;border-radius:12px;overflow:hidden}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid #2a3d63;background:#14213a}
.ddd-hero{background:linear-gradient(135deg,#16305c 0%,#0c1424 70%);border:1px solid #23406f;border-radius:18px;padding:18px 20px;margin-bottom:14px;box-shadow:0 6px 24px rgba(0,0,0,.35)}
.ddd-strip{display:flex;gap:8px;overflow-x:auto;padding:4px 2px 10px;scrollbar-width:thin}
.ddd-day{flex:0 0 76px;text-align:center;background:linear-gradient(160deg,#111c33,#0c1424);border:1px solid #1e2d4a;border-radius:14px;padding:10px 4px}
.ddd-day.ddd-warn{border-color:#f59e0b;box-shadow:0 0 0 1px #f59e0b55}
.ddd-day .dn{font-weight:600;font-size:.85rem}.ddd-day .dd{font-size:.68rem;color:#8fa3bf}
.ddd-day .de{font-size:1.6rem;margin:4px 0}.ddd-day .dh{font-weight:700;color:#fb923c}.ddd-day .dl{color:#38bdf8}
.ddd-day .dx{font-size:.68rem;color:#cbd5e1;min-height:1em;margin-top:3px}
</style>"""


def theme():
    st.markdown(CSS, unsafe_allow_html=True)


def weighting():
    """Weighting switch shown at the top of a page; the choice follows you across pages. Returns 'load' or 'pop'."""
    from ddd import core as C
    keys = list(C.MODES)
    cur = st.session_state.get("_wm", "load")

    def _set():
        st.session_state["_wm"] = keys[[C.MODES[k] for k in keys].index(st.session_state["wm_w"])]

    st.radio("Weighting", [C.MODES[k] for k in keys], index=keys.index(cur), horizontal=True, key="wm_w", on_change=_set,
             help="Load-weighted: a few cities weighted by electrical/gas demand. Population-weighted: more cities weighted by metro population. "
                  "Both weight degree-days city by city.")
    if C._dir().name == "snapshots":
        st.caption("⚠️ Saved run history is still the old method (temperature averaged across cities). Run the model-snapshot workflow to start the new history; "
                   "run-over-run changes may show a small one-time step until then.")
    return st.session_state.get("_wm", "load")
