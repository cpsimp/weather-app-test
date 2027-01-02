import datetime as dt, json
import numpy as np, pandas as pd, pytest, requests
from ddd import core as C, maps as MP, runs as R, trader as TR

START = dt.date(2027, 1, 2)
UTC = dt.timezone.utc


def run(first, n, v):
    days = [(first + dt.timedelta(i)).isoformat() for i in range(n)]
    return pd.DataFrame({"hdd": float(v), "cdd": 0.0}, index=days)


def test_missing_model_is_not_a_forecast_change():
    prior_day = START - dt.timedelta(1)
    cur = {"ecens": run(START, 15, 30), "gefs": run(START, 15, 40), "icon": run(START, 7, 20)}
    prev = {"ecens": run(prior_day, 15, 30), "icon": run(prior_day, 7, 20)}  # no GEFS, and ICON ends a day earlier
    a, b = C.like_for_like(cur, prev, START.isoformat())
    assert R.rev_strict(a, b, list(a.index[:14]), "hdd") == pytest.approx(0)


def test_real_change_is_kept():
    a, b = C.like_for_like({"ecens": run(START, 15, 32)}, {"ecens": run(START, 15, 30)}, START.isoformat())
    assert R.rev_strict(a, b, list(a.index[:14]), "hdd") == pytest.approx(28)


def test_no_common_model():
    a, b = C.like_for_like({"ecens": run(START, 15, 32)}, {"gefs": run(START, 15, 30)}, START.isoformat())
    assert a.empty and b.empty
    assert R.rev_strict(a, b, [START.isoformat()], "hdd") is None


def test_old_runs_are_left_out_of_latest():
    now = dt.datetime(2027, 1, 2, 0, tzinfo=UTC)
    store = {"ecens": {now: (run(START, 15, 30), "meta")}, "gefs": {now - dt.timedelta(days=7): (run(START, 15, 50), "meta")}}
    cur, _, info = R.pair("PJM RTO", 24, store)
    assert list(cur) == ["ecens"] and list(info) == ["ecens"]


def test_desk_ignores_composition():
    now = dt.datetime(2027, 1, 2, 0, tzinfo=UTC)
    day = dt.timedelta(days=1)
    store = {"X": {"ecens": {now - day: (run(START - day, 15, 30), "meta"), now: (run(START, 15, 30), "meta")}, "gefs": {now: (run(START, 15, 50), "meta")}}}
    row = TR.desk(["X"], store, "load", START, "hdd", 24, lambda r: None).iloc[0]
    assert row["Δ vs 24h run"] == pytest.approx(0) and row["Read"] == "Little changed"


def test_get_stops_at_once_on_daily_quota(web):
    web.fail = lambda u, p: "Daily API request limit exceeded. Please try again tomorrow."
    with pytest.raises(C.QuotaError):
        C.get(C.FCST, {})
    assert len(web.calls) == 1


def test_get_retries_a_timeout(web):
    web.fail = lambda u, p: requests.Timeout("slow") if len(web.calls) < 3 else None
    assert C.get(C.FCST, dict(latitude=40, longitude=-75, daily="temperature_2m_mean"))["daily"]["time"]


def test_each_city_is_downloaded_once_and_failures_retried(web):
    boston = str(C.CITIES["Boston"][0])
    tried = []

    def fail(u, p):
        if boston in p["latitude"].split(",") and len(tried) < 3:
            tried.append(1)
            return requests.Timeout("slow")
    web.fail = fail
    times, got, err = C.fetch_city_members("gefs", C.today_est())
    assert err is None and set(got) == set(C.CITIES) and len(times) == 35
    asked = [x for _, p in web.calls for x in p["latitude"].split(",")]
    assert len(asked) == len(C.CITIES) + 3 * 4  # one clean pass plus three retries of one group


def test_maps_due_by_age(web):
    f = C.DATA / "maps" / "grid.json"
    now = dt.datetime(2027, 1, 2, 9, tzinfo=UTC)
    for hours, want in ((6, False), (18, False), (24, True)):
        f.write_text(json.dumps({"run": (now - dt.timedelta(hours=hours)).isoformat()}))
        assert MP.due(now) is want
    f.unlink()
    assert MP.due(now)
