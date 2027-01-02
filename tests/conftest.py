"""A fake Open-Meteo / NWS / CPC, so tests need no network. Every test works on a copy of data/."""
import datetime as dt, shutil, sys, time, zlib
from pathlib import Path
import numpy as np, pytest, requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ddd import core as C  # noqa: E402

MEMBERS = {"ecmwf_ifs025": 51, "ecmwf_aifs025": 51, "gfs05": 31, "gem_global": 21, "icon_seamless": 40, "ukmo_global_ensemble_20km": 18}
LEVEL = {"min": 28, "max": 44, "mean": 36, "height": 5500, "wind_speed": 7, "shortwave": 120, "gusts": 20}


class Reply:
    ok, status_code = True, 200

    def __init__(self, j=None, text=""):
        self._j, self.text = j, text

    def json(self):
        return self._j

    def raise_for_status(self):
        pass


class FakeWeb:
    def __init__(self):
        self.calls, self.fail = [], lambda url, p: None

    def get(self, url, params=None, **kw):
        p = params or {}
        self.calls.append((url, p))
        bad = self.fail(url, p)
        if isinstance(bad, Exception):
            raise bad
        if bad:
            return Reply({"error": True, "reason": bad})
        if "weather.gov" in url:
            return Reply({"features": [{"properties": {"event": "Winter Storm Warning", "severity": "Severe"}}]})
        if "cwlinks" in url:
            t = C.today_est()
            row = lambda lead, init, d: f"{lead},{init},{0.5},{d}"
            days = [row(0, t - dt.timedelta(k), t - dt.timedelta(k)) for k in range(20, 0, -1)] + [row(k, t, t + dt.timedelta(k)) for k in range(0, 16)]
            return Reply(text="lead,init,v,valid\n" + "\n".join(days))
        if "open-meteo.com/v1" not in url:
            raise requests.ConnectionError(f"not faked: {url}")
        out = [self._point(float(a), float(b), url, p) for a, b in zip(str(p["latitude"]).split(","), str(p["longitude"]).split(","))]
        return Reply(out if len(out) > 1 else out[0])

    def _point(self, lat, lon, url, p):
        t = C.today_est()
        if "start_date" in p:
            a, b = dt.date.fromisoformat(p["start_date"]), dt.date.fromisoformat(p["end_date"])
        else:
            a, b = t - dt.timedelta(p.get("past_days", 0)), t + dt.timedelta(p.get("forecast_days", 7) - 1)
        days = [(a + dt.timedelta(i)).isoformat() for i in range((b - a).days + 1)]
        n = MEMBERS.get(p.get("models"), 1) if "ensemble" in url else 51 if "seasonal" in url else 1
        out = {"latitude": lat, "longitude": lon}
        for kind, times in (("daily", days), ("hourly", [f"{d}T{h:02d}:00" for d in days for h in range(24)])):
            if kind not in p:
                continue
            out[kind] = {"time": times}
            for v in p[kind].split(","):
                base = next((x for k, x in LEVEL.items() if k in v), 0.1) - (lat - 40 if "temperature" in v else 0)
                rng = np.random.default_rng(zlib.crc32(f"{lat}{lon}{v}{p.get('models')}".encode()))
                for m in range(n):
                    out[kind][v if m == 0 else f"{v}_member{m:02d}"] = np.round(np.abs(base + rng.normal(0, 3 if base > 1 else .05, len(times))), 2).tolist()
        if "current" in p:
            out["current"] = {k: 1 for k in p["current"].split(",")} | {"time": f"{t}T12:00"}
        return out


@pytest.fixture
def web(monkeypatch, tmp_path):
    import streamlit as st
    st.cache_data.clear()
    shutil.copytree(ROOT / "data", tmp_path / "data")
    monkeypatch.setattr(C, "DATA", tmp_path / "data")
    monkeypatch.setitem(C.JOB, "deadline", None)
    monkeypatch.chdir(tmp_path)
    nap = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: nap(min(s, 0.002)))  # not a no-op: Streamlit's test runner polls with it
    w = FakeWeb()
    monkeypatch.setattr(requests, "get", w.get)
    return w
