"""Fit daily load (GW) to degree-days and write data/load_fit.json. Run by hand, about once a quarter; the app and the snapshot job never run it.

    python tools/fit_load.py load.csv

load.csv is NOT stored in this public repo (it came from a Grid Status subscription). It needs a `date` column and, for each of rto, east, west, dom, nyiso and
ercot, `<name>_avg` and `<name>_max`: the mean and the highest hourly load of the local day, in GW. Sources (Grid Status dataset ids):
  pjm_load_metered_hourly     sum of mw by mkt_region: RTO, MIDATL (east), WEST (west), SOUTH (dom); New York days
  nyiso_zonal_load_hourly     sum of load over the 11 zones; New York days
  ercot_load_by_weather_zone  system_total; Chicago days

The error stored next to each fit is from days the fit had not seen: each of the last four quarters is predicted by a fit on earlier days only, using the weather
that actually happened. Forecast weather adds to it.
"""
import datetime as dt, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ddd import core as C, hist as HI, load as LD  # noqa: E402

COL = dict(zip(LD.REGS, ("rto", "east", "west", "dom", "nyiso", "ercot")))


def solve(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def main(csv):
    L = pd.read_csv(csv, index_col=0)
    obs = json.loads((C.DATA / "obs.json").read_text())
    first, last = L.index[0], min(L.index[-1], obs["through"])
    end = pd.Timestamp(last) + pd.Timedelta(days=1)
    cuts = [(end - pd.DateOffset(months=m)).strftime("%Y-%m-%d") for m in (12, 9, 6, 3, 0)]
    out = {"from": first, "through": last, "test_from": cuts[0], "terms": LD.TERMS, "modes": {}}
    for mode in C.MODES:
        out["modes"][mode] = {}
        for reg, c in COL.items():
            dd = HI.region_dd(reg, mode, dt.date.fromisoformat(last) + dt.timedelta(days=1), obs)
            dd = dd[dd.index >= (pd.Timestamp(first) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
            x, days = LD.features(dd)[1:], dd.index[1:]
            r = {}
            for key, src in (("avg", "avg"), ("peak", "max")):
                y = L[f"{c}_{src}"].reindex(days).to_numpy(float)
                ok = np.isfinite(y) & np.isfinite(x).all(1)
                miss = []
                for a, b in zip(cuts, cuts[1:]):
                    tr, te = ok & (days < a), ok & (days >= a) & (days < b)
                    miss.append(y[te] - x[te] @ solve(x[tr], y[tr]))
                e, seen = np.concatenate(miss), y[ok & (days >= cuts[0])]
                r[key] = {"coef": [round(float(v), 6) for v in solve(x[ok], y[ok])], "mae": round(float(np.abs(e).mean()), 2), "bias": round(float(e.mean()), 2),
                          "mape": round(float((np.abs(e) / seen).mean() * 100), 1), "days": int(ok.sum())}
            out["modes"][mode][reg] = r
            print(f"{mode:5}{reg:10} avg miss {r['avg']['mae']:.2f} GW ({r['avg']['mape']}%)  peak miss {r['peak']['mae']:.2f} GW ({r['peak']['mape']}%)")
    LD.FIT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
