import json
import numpy as np, pandas as pd, pytest
from conftest import ROOT
from ddd import core as C, load as LD

FIT = json.loads((ROOT / "data" / "load_fit.json").read_text())


def days(start, hdd, cdd=None):
    n = len(hdd)
    return pd.DataFrame({"hdd": np.array(hdd, float), "cdd": np.zeros(n) if cdd is None else np.array(cdd, float)}, index=pd.date_range(start, periods=n).strftime("%Y-%m-%d"))


def test_every_power_region_has_a_usable_fit():
    assert FIT["terms"] == LD.TERMS
    for mode in C.MODES:
        assert set(FIT["modes"][mode]) == set(LD.REGS) == set(C.REG) - {"ConUS Gas"}
        for r in LD.REGS:
            for s in ("avg", "peak"):
                assert len(FIT["modes"][mode][r][s]["coef"]) == len(LD.TERMS) and FIT["modes"][mode][r][s]["mape"] < 4


@pytest.mark.parametrize("reg", LD.REGS)
def test_more_weather_means_more_load(reg):
    cold, hot = days("2027-01-11", [30] * 7), days("2027-07-12", [0] * 7, [12] * 7)
    assert LD.per_degree(FIT, reg, "load", cold, "hdd") > 0 and LD.per_degree(FIT, reg, "load", hot, "cdd") > 0
    p = LD.predict(FIT, reg, "load", cold)
    assert (p.peak > p.avg).all()


def test_weekends_and_holidays_are_lower():
    p = LD.predict(FIT, "PJM RTO", "load", days("2026-12-21", [30] * 14)).avg
    assert p["2026-12-26"] < p["2026-12-23"] and p["2026-12-25"] < p["2026-12-23"] and p["2027-01-01"] < p["2026-12-30"]


def test_day_before_matters_only_for_the_first_day():
    d = days("2027-01-11", [30] * 7)
    a, b = LD.predict(FIT, "PJM RTO", "load", d).avg, LD.predict(FIT, "PJM RTO", "load", d, before=(50, 0)).avg
    assert b.iloc[0] > a.iloc[0] and np.allclose(a.iloc[1:], b.iloc[1:])


def test_outlook():
    bl = days("2027-01-02", [30] * 20)
    nm = {d[5:]: [30.0, 0.0, 29.0, 0.0] for d in pd.date_range("2027-01-01", periods=40).strftime("%Y-%m-%d")}
    o = LD.outlook(FIT, "PJM RTO", "load", bl, nm, (30, 0), bl, bl.assign(hdd=28.0))
    assert np.allclose(o["days"].avg, o["days"].avg_n)  # normal weather gives normal load
    assert 1 < o["rev"][7] < 4 and 1 < o["rev"][14] < 4
    assert LD.outlook(FIT, "PJM RTO", "load", bl, None, None, bl.iloc[:10], bl)["rev"][14] is None
    assert LD.outlook(FIT, "PJM RTO", "load", bl, None)["days"].avg_n.isna().all()
    assert LD.outlook(FIT, "ConUS Gas", "load", bl) is None and LD.outlook(None, "PJM RTO", "load", bl) is None
