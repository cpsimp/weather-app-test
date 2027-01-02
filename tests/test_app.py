"""Run the real snapshot job and every page against the fake services."""
import json
import pytest, requests
from streamlit.testing.v1 import AppTest
from conftest import ROOT
from ddd import core as C

PAGES = sorted(p.name for p in (ROOT / "views").glob("*.py"))


def open_page(name, **query):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    return at if name == "today.py" else at.switch_page(f"views/{name}").run()


def test_job_then_pages(web):
    import snapshot
    snapshot.main()
    steps = json.loads((C.DATA / "job.json").read_text())["steps"]
    assert all(v.startswith("ok") for v in steps.values()), steps
    snap = C.load_snap(C.list_snaps()[-1])
    assert snap["errors"] == []
    assert all(set(snap["data"][md][r]) == set(C.MODELS) for md in C.MODES for r in C.REG)
    C.JOB["deadline"] = None
    for name in PAGES:
        web.calls.clear()
        at = open_page(name)
        assert not at.exception, (name, at.exception[0].value)
        assert not at.error, (name, [e.value for e in at.error])
        quiet = [c.value for c in at.caption if "unavailable:" in c.value.lower() or "unavailable right now" in c.value.lower()]
        assert not quiet, (name, quiet)  # pages turn exceptions into small captions
        if name not in ("summary.py", "forecast.py"):  # these two are live by design
            assert not web.calls, (name, web.calls[0][0])


def test_timeouts_do_not_freeze_the_rest(web):
    """One city group that always times out must only cost the regions that use it, never the later steps."""
    import snapshot
    miami = str(C.CITIES["Miami"][0])
    web.fail = lambda u, p: requests.Timeout("slow") if "ensemble" in u and p.get("daily") == "temperature_2m_mean" and miami in p["latitude"].split(",") else None
    snapshot.main()
    snap = C.load_snap(C.list_snaps()[-1])
    assert snap["errors"] and "ecens" in snap["data"]["load"]["PJM RTO"] and "ecens" not in snap["data"]["load"]["ConUS Gas"]
    steps = json.loads((C.DATA / "job.json").read_text())["steps"]
    assert all(v.startswith("ok") for v in steps.values()), steps


def test_quota_keeps_old_snapshots(web):
    import snapshot
    before = C.list_snaps()
    web.fail = lambda u, p: "Daily API request limit exceeded."
    with pytest.raises(SystemExit):
        snapshot.main()
    assert C.list_snaps() == before


@pytest.mark.parametrize("name", PAGES)
def test_page_survives_outage(web, name):
    web.fail = lambda u, p: requests.ConnectionError("down")
    at = open_page(name)
    assert not at.exception, at.exception[0].value


def test_link_round_trip(web):
    at = open_page("today.py", reg="NYISO", met="cdd")
    assert at.session_state["_reg"] == "NYISO"
    at.button_group(key="w_reg").set_value("ERCOT").run()
    assert at.query_params["reg"] in ("ERCOT", ["ERCOT"])
