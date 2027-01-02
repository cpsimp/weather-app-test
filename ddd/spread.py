"""Ensemble spread for the Summary page (no Streamlit): weekly P10 / P90, tail shares and the 15-day fan. The snapshot job saves the results in data/pre/spread.json."""
from __future__ import annotations
import numpy as np
from . import core as C

FAN_MODELS = ("ecens", "aifs", "gefs", "geps")
MODELS = (*FAN_MODELS, "ec46")
SCAN_MODELS = ("ecens", "gefs")
FAN_DAYS = 15


def wpct(v, w, q):
    o = np.argsort(v)
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    cw = (np.cumsum(w) - w / 2) / w.sum()
    return float(np.interp(q / 100, cw, v))


def week_members(mem, a, b):
    Tw, H, Cd = mem
    sub = Tw[:, a:b]
    if sub.shape[1] < b - a:
        return None
    keep = ~np.isnan(sub).any(1)
    if keep.sum() < 5:
        return None
    return dict(H=H[keep, a:b].sum(1), C=Cd[keep, a:b].sum(1), Tm=sub[keep].mean(1))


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


def fan(E):
    """Next 15 days, every member pooled with each model weighted equally: daily P10 / mean / P90 and the three highest and lowest members, for H and C."""
    dm = {mk: E[mk] for mk in FAN_MODELS if mk in E and E[mk][1][0].shape[1] >= FAN_DAYS}
    if not dm:
        return None
    out = {"t": list(next(iter(dm.values()))[0][:FAN_DAYS])}
    for j, key in ((1, "H"), (2, "C")):
        Z, W, tags = [], [], []
        for mk, (_, m) in dm.items():
            dd = m[j][:, :FAN_DAYS]
            ok = ~np.isnan(dd).any(1)
            Z.append(dd[ok]); W.append(np.full(ok.sum(), 1 / max(ok.sum(), 1)))
            tags += [f"{C.MODELS[mk][0]} #{i}" for i in np.where(ok)[0]]
        Z, W = np.vstack(Z), np.concatenate(W)
        if not len(Z):
            return None
        o = np.argsort(Z.sum(1))
        pick = lambda ix: [[tags[i], [round(float(v), 1) for v in Z[i]]] for i in ix]
        out[key] = dict(p10=[wpct(z, W, 10) for z in Z.T], p90=[wpct(z, W, 90) for z in Z.T], mean=[float(np.average(z, weights=W)) for z in Z.T], hi=pick(o[::-1][:3]), lo=pick(o[:3]))
    return out


def build(E):
    """Everything the Summary page shows for one region from {model: (days, (Tw, H, Cd))}; JSON-friendly."""
    E = {k: E[k] for k in MODELS if k in E}
    return {"weeks": analyse(E), "fan": fan(E), "scan": analyse({k: E[k] for k in SCAN_MODELS if k in E}, 2)}


def from_json(d):
    """Undo JSON's text keys for week numbers."""
    return {**d, **{k: {int(w): r for w, r in d[k].items()} for k in ("weeks", "scan")}}
