"""Shared look & feel, shared selections (region / metric / weighting follow you between pages) and the data-freshness bar."""
import datetime as dt
import streamlit as st
from . import core as C

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button {font-family:'Inter',system-ui,sans-serif}
.block-container{padding:3.9rem 1rem 3rem;max-width:1200px}
header[data-testid=stHeader]{background:#070d19}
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
.ddd-fresh{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 10px;font-size:.72rem;color:#8fa3bf}
.ddd-chip{border:1px solid #1e2d4a;border-radius:999px;padding:2px 9px;background:#0c1424;white-space:nowrap}
.ddd-chip.ok{border-color:#14532d;color:#86efac}.ddd-chip.warn{border-color:#92400e;color:#fcd34d}.ddd-chip.bad{border-color:#7f1d1d;color:#fca5a5}
@media(max-width:640px){
 [data-testid=stHorizontalBlock]:has([data-testid=stMetric]):not(:has([data-testid=stMarkdown])){gap:.6rem}
 [data-testid=stHorizontalBlock]:has([data-testid=stMetric]):not(:has([data-testid=stMarkdown]))>[data-testid=stColumn]{flex:1 1 calc(50% - .6rem)!important;min-width:calc(50% - .6rem)!important}
 [data-testid=stMetricValue]{font-size:1.5rem}
}
</style>"""


def theme():
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- shared selections
def _season_metric():
    return "HDD" if C.today_est().month in (10, 11, 12, 1, 2, 3, 4) else "CDD"


def init_state():
    """Seed the shared selections once per session (old bookmarks like ?reg=NYISO&met=cdd still work)."""
    qp, ss = st.query_params, st.session_state
    if "_reg" not in ss:
        ss["_reg"] = qp.get("reg") if qp.get("reg") in C.REG else "PJM RTO"
    if "_met" not in ss:
        m = (qp.get("met") or "").upper()
        ss["_met"] = m if m in ("HDD", "CDD") else _season_metric()
    if "_wm" not in ss:
        ss["_wm"] = qp.get("wm") if qp.get("wm") in C.MODES else "load"


def sync_url():
    """Keep the address bar in step with the selections, so a copied link or bookmark opens the same view."""
    ss = st.session_state
    want = {"reg": ss["_reg"], "met": ss["_met"].lower(), "wm": ss["_wm"]}
    if {k: st.query_params.get(k) for k in want} != want:
        st.query_params.update(want)


def region():
    ss = st.session_state

    def _set():
        v = ss.get("w_reg")
        if v:
            ss["_reg"] = v
    st.pills("Region", list(C.REG), default=ss["_reg"], key="w_reg", on_change=_set, label_visibility="collapsed")
    return ss["_reg"]


def metric(key="w_met"):
    ss = st.session_state

    def _set():
        v = ss.get(key)
        if v:
            ss["_met"] = v
    st.segmented_control("Metric", ["HDD", "CDD"], default=ss["_met"], key=key, on_change=_set, label_visibility="collapsed")
    return ss["_met"]


def weighting():
    ss = st.session_state
    keys = list(C.MODES)

    def _set():
        ss["_wm"] = keys[[C.MODES[k] for k in keys].index(ss["w_wm"])]
    st.radio("Weighting", [C.MODES[k] for k in keys], index=keys.index(ss["_wm"]), horizontal=True, key="w_wm", on_change=_set, label_visibility="collapsed",
             help="Load-weighted: cities weighted by electric load (power regions) or gas deliveries (ConUS Gas). Population-weighted: more cities weighted by metro population. "
                  "Both weight degree-days city by city.")
    return ss["_wm"]


def controls(reg=True, met=True, wm=True):
    """Selection row for a page. Returns (region, 'hdd'/'cdd', 'load'/'pop'); anything not requested comes back as the shared value."""
    ss = st.session_state
    r = region() if reg else ss["_reg"]
    if met and wm:
        c1, c2 = st.columns([1, 2])
        with c1:
            m = metric()
        with c2:
            w = weighting()
    else:
        m = metric() if met else ss["_met"]
        w = weighting() if wm else ss["_wm"]
    return r, m.lower(), w


# ---------------------------------------------------------------- data freshness bar
@st.cache_data(ttl=300, show_spinner=False)
def _fresh():
    names = C.list_snaps()
    if not names:
        return None
    sn = C.load_snap(names[-1])
    return dict(run=sn.get("run"), runs=sn.get("runs", {}), errors=sn.get("errors", []), n=len(names), legacy=C._dir().name == "snapshots")


def freshness():
    from . import runs as R
    f = _fresh()
    if not f:
        st.caption("No snapshots yet: run the model-snapshot workflow in GitHub Actions.")
        return
    now = dt.datetime.now(dt.timezone.utc)
    chips = []
    for mk, info in f["runs"].items():
        init = dt.datetime.fromisoformat(info["init"])
        age = (now - init).total_seconds() / 3600
        lim = 24 / len(R.CYCLES[mk]) + R.LAG[mk] + 3
        cls = "ok" if age <= lim else "warn" if age <= lim + 12 else "bad"
        chips.append(f'<span class="ddd-chip {cls}" title="initialised {init:%b %d %H}Z, {age:.0f}h ago">{C.MODELS[mk][0]} {init:%H}Z</span>')
    sage = (now - dt.datetime.fromisoformat(f["run"])).total_seconds() / 3600 if f.get("run") else None
    scls = "ok" if sage is not None and sage <= 9 else "warn" if sage is not None and sage <= 18 else "bad"
    head = f'<span class="ddd-chip {scls}">Snapshot {sage:.0f}h ago</span>' if sage is not None else ""
    if f["errors"]:
        head += f'<span class="ddd-chip warn">{len(f["errors"])} fetch error(s) in last snapshot</span>'
    if f["legacy"]:
        head += '<span class="ddd-chip warn">history: old method</span>'
    from . import data as D  # imported late: data.py imports streamlit caches that need the page set up first
    lag = D.obs_age()
    if lag is None or lag > 1:
        head += f'<span class="ddd-chip bad" title="The scorecard, analogs and storage weeks depend on observed weather. See Status.">Observed weather {"missing" if lag is None else f"{lag} days behind"}</span>'
    st.markdown(f'<div class="ddd-fresh">{head}{"".join(chips)}</div>', unsafe_allow_html=True)
