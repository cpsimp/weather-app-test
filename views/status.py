import datetime as dt, json, time
import numpy as np, pandas as pd, requests, streamlit as st
from ddd import core as C, runs as R, ui, data as D

st.title("🩺 Status")
T = C.today_est()
now = dt.datetime.now(dt.timezone.utc)
names = C.list_snaps()
if not names:
    st.info("No snapshots yet. Run the model-snapshot workflow in GitHub Actions.")
    st.stop()
sn = C.load_snap(names[-1])
sage = (now - dt.datetime.fromisoformat(sn["run"])).total_seconds() / 3600

k = st.columns(4)
k[0].metric("Latest snapshot", f"{sage:.0f}h ago", sn["run"][:16].replace("T", " ") + "Z", delta_color="off")
k[1].metric("Snapshots stored", len(names), "new format (both weightings)" if C._dir().name == "snap2" else "old format only", delta_color="off")
k[2].metric("Fetch errors, last run", len(sn.get("errors", [])), delta_color="off")
miss = C.missing_city_norms()
k[3].metric("City normals saved", f"{len(C.CITIES) - len(miss)}/{len(C.CITIES)}", f"{len(miss)} still downloading" if miss else "complete", delta_color="off")

jb = D.job()
if jb:
    bad = {k_: v for k_, v in jb["steps"].items() if not v.startswith("ok")}
    st.subheader("Last snapshot job")
    st.caption(f"{jb['run'][:16].replace('T', ' ')}Z, took {jb['minutes']:.0f} min")
    for k_, v in bad.items():
        st.error(f"**{k_}**: {v}")
    if not bad:
        st.success("Every step finished: " + ", ".join(jb["steps"]) + ".")
lag = D.obs_age()
if lag is None or lag > 1:
    st.error(f"Observed weather is {'missing' if lag is None else f'{lag} days behind'}. The scorecard is frozen, analogs may not build, and storage weeks fall back to slow live downloads until the snapshot job updates it.")

st.subheader("Model runs in the latest snapshot")
rows = []
for mk, info in sn.get("runs", {}).items():
    init = dt.datetime.fromisoformat(info["init"])
    age = (now - init).total_seconds() / 3600
    lim = 24 / len(R.CYCLES[mk]) + R.LAG[mk] + 3
    rows.append({"Model": C.MODELS[mk][0], "Run (UTC)": f"{init:%b %d %HZ}", "Source": info["src"], "Age (h)": age, "Status": "ok" if age <= lim else "late" if age <= lim + 12 else "stale"})
st.dataframe(pd.DataFrame(rows).style.format({"Age (h)": "{:.0f}"}), hide_index=True, width="stretch")
st.caption("'meta' = run time read from Open-Meteo; 'inferred' = worked out from the usual schedule. A model is 'late' once its newest run is older than one cycle plus its usual publishing delay.")

st.subheader("Fetch failures, last 20 snapshots")
cnt = {}
for n in names[-20:]:
    try:
        for e in C.load_snap(n).get("errors", []):
            key = e.split(":")[0]
            cnt[key] = cnt.get(key, 0) + 1
    except Exception:
        pass
if cnt:
    st.dataframe(pd.DataFrame(sorted(cnt.items(), key=lambda x: -x[1]), columns=["Region/model", "Failures"]), hide_index=True, width="stretch")
    st.caption("A few timeouts are normal (Open-Meteo is a free service). The same one failing every run means a real problem.")
else:
    st.success("No fetch failures recorded.")
if sn.get("errors"):
    with st.expander("Latest errors"):
        for e in sn["errors"]:
            st.text(e)

if miss:
    with st.expander(f"City normals still missing ({len(miss)})"):
        st.write(", ".join(miss))
        st.caption("The snapshot job downloads 4 per run. Until all a region's cities are saved, population-weighted normals show as n/a for it.")

try:
    al = json.loads((C.DATA / "alerts.json").read_text())
    st.subheader("Last alert check")
    st.caption(f"{al['run'][:16]}Z · " + (", ".join(f"{a['region']} {a['metric']} {a['rev']:+.0f}" for a in al["alerts"]) if al["alerts"] else "no shifts above the threshold"))
except Exception:
    pass

st.subheader("Precomputed data")
rows = []
for rel, present, fresh, run in D.pre_status():
    rows.append({"File": rel, "Saved": "yes" if present else "no", "Used by pages": "yes (fresh)" if fresh else "yes (age shown on the page)" if present and rel.startswith(("maps/", "score")) else ("no (stale, using live data)" if present else "not saved yet"), "Written": (run or "")[:16]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
have, total, old = D.hist_status()
st.markdown(f"**Analog history:** {have} of {total} cities saved" + (f" (oldest ends {old})" if old else "") + ". The job adds several per run, then only tops them up monthly.")
st.caption("Written by the snapshot job. Pages fall back to live downloads when a file is missing or from an earlier day. Maps and the scorecard have no live fallback: those pages show the saved file and its date.")

st.subheader("Tools")
c1, c2, c3 = st.columns(3)
if c1.button("Clear cached data"):
    st.cache_data.clear()
    st.success("Cleared. Pages will reload fresh data on next view.")
if c2.button("Test Open-Meteo"):
    t0 = time.time()
    try:
        r = requests.get(C.ENS, params=dict(latitude=40, longitude=-75, daily="temperature_2m_mean", models="gfs05", forecast_days=2), timeout=20)
        if r.ok:
            st.success(f"Ensemble API answered {r.status_code} in {time.time() - t0:.1f}s")
        else:
            st.error(f"HTTP {r.status_code}: {r.text[:120]}")
    except Exception as e:
        st.error(f"Could not reach Open-Meteo: {str(e)[:100]}")
c3.link_button("GitHub Actions", "https://github.com/cpsimp/weather-app-test/actions")

with st.expander("City weights used for each region"):
    for r in C.REG:
        t = pd.DataFrame({"City": C.cities(r), "Load-weighted %": C.wvec(r, "load") * 100, "Population-weighted %": C.wvec(r, "pop") * 100})
        st.markdown(f"**{r}**")
        st.dataframe(t.style.format({"Load-weighted %": "{:.0f}", "Population-weighted %": "{:.0f}"}), hide_index=True, width="stretch")
    st.caption("Population weights are rough metro-population shares, not an official dataset. Edit them in ddd/core.py.")
