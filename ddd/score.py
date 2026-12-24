"""Model scorecard (no Streamlit): how far each saved forecast missed the observed degree-days, by lead week, plus skill-tuned blend weights.

Written to data/score.json by the snapshot job. Observed values come from data/obs.json (daily city temperatures).
"""
from __future__ import annotations
import json, datetime as dt
import numpy as np, pandas as pd
from . import core as C, pre as PRE

MIN_N = 40  # forecast-day samples a model needs in a lead week before its skill moves its weight
SHRINK = 0.5  # final weight = SHRINK * standard + (1 - SHRINK) * skill-based
BACKTEST_SNAPS = 80  # the newest N snapshots are used for the blend backtest
FIELDS = 7  # n, sum err hdd, sum abs hdd, sum sq hdd, sum err cdd, sum abs cdd, sum sq cdd


def lead_week(lead):
    return min(6, lead // 7 + 1)


def _acc(agg, key, h, c, oh, oc):
    a = agg.get(key)
    if a is None:
        a = agg[key] = [0.0] * FIELDS
    eh, ec = h - oh, c - oc
    a[0] += 1
    a[1] += eh; a[2] += abs(eh); a[3] += eh * eh
    a[4] += ec; a[5] += abs(ec); a[6] += ec * ec


def observed(obs, T):
    return {(r, m): PRE.actual_from_obs(r, obs["from"], m, T, obs) for r in C.REG for m in C.MODES}


def accumulate(snaps, obsdd, T, with_blend=False, W=None):
    """agg[(mode, reg, mk, week)] -> sums. With with_blend, also fills mk='blend' (standard weights, or W when given)."""
    agg = {}
    for s in snaps:
        start = dt.date.fromisoformat(s["start"])
        for mode in C.MODES:
            for reg in C.REG:
                od = obsdd.get((reg, mode))
                if od is None or od.empty:
                    continue
                oh, oc = od["hdd"].to_dict(), od["cdd"].to_dict()
                raw = C.snap_raw(s, reg, mode)
                for mk, m in raw.items():
                    for d, (h, c) in m.items():
                        if d in oh and d < T.isoformat() and not (np.isnan(oh[d]) or np.isnan(oc[d])):
                            lead = (dt.date.fromisoformat(d) - start).days
                            if lead >= 0:
                                _acc(agg, (mode, reg, mk, lead_week(lead)), h, c, oh[d], oc[d])
                if with_blend:
                    mm = C.snap_models(s, reg, mode)
                    if not mm:
                        continue
                    b = blend_w(mm, s["start"], W[mode][reg] if W else None)
                    for d, r in b.iterrows():
                        if d in oh and d < T.isoformat() and not (np.isnan(oh[d]) or np.isnan(oc[d])):
                            lead = (dt.date.fromisoformat(d) - start).days
                            if lead >= 0:
                                _acc(agg, (mode, reg, "blend", lead_week(lead)), r.hdd, r.cdd, oh[d], oc[d])
    return agg


def blend_w(models, start, W=None):
    """Same as core.blend_daily, but with optional per-lead-week weights W = {week(int or str): {model: weight}}."""
    if W is None:
        return C.blend_daily(models, start)
    dates = sorted(set().union(*[set(d.index) for d, _ in models.values()])) if models else []
    rows = {}
    for ds in dates:
        w = min(6, max(1, (pd.Timestamp(ds) - pd.Timestamp(start)).days // 7 + 1))
        ww = W.get(w) or W.get(str(w)) or C.WT[w]
        h = c = sw = 0.0
        for mk, (d, _) in models.items():
            k = ww.get(mk, 0)
            if k and ds in d.index:
                h += k * d.at[ds, "hdd"]; c += k * d.at[ds, "cdd"]; sw += k
        if sw:
            rows[ds] = (h / sw, c / sw)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["hdd", "cdd"])


def weights(agg):
    """Skill-tuned weights per mode / region / lead week: half the standard weight, half inverse-MSE among models with enough samples."""
    W = {m: {r: {} for r in C.REG} for m in C.MODES}
    for mode in C.MODES:
        for reg in C.REG:
            for w in range(1, 7):
                st_ = C.WT[w]
                tot = sum(st_.values())
                std = {k: v / tot for k, v in st_.items()}
                raw = {}
                for mk in st_:
                    a = agg.get((mode, reg, mk, w))
                    if a and a[0] >= MIN_N:
                        mse = (a[3] + a[6]) / a[0]
                        raw[mk] = 1.0 / max(mse, 0.05)
                if len(raw) < 2:
                    W[mode][reg][w] = std
                    continue
                mass = sum(std[k] for k in raw)
                rs = sum(raw.values())
                skill = {k: (raw[k] / rs) * mass if k in raw else std[k] for k in std}
                fin = {k: SHRINK * std[k] + (1 - SHRINK) * skill[k] for k in std}
                z = sum(fin.values())
                W[mode][reg][w] = {k: v / z for k, v in fin.items()}
    return W


def summarize(agg):
    out = {m: {r: {} for r in C.REG} for m in C.MODES}
    for (mode, reg, mk, w), a in agg.items():
        n = a[0]
        if n < 1:
            continue
        out[mode][reg].setdefault(mk, {})[str(w)] = [int(n), a[1] / n, a[2] / n, float(np.sqrt(a[3] / n)), a[4] / n, a[5] / n, float(np.sqrt(a[6] / n))]
    return out


def build(T, obs, snaps=None, log=print):
    names = C.list_snaps()
    snaps = snaps or [C.load_snap(n) for n in names]
    snaps = [s for s in snaps if s.get("ver") == 2]
    if not snaps or not obs:
        raise RuntimeError("no v2 snapshots or no observations")
    obsdd = observed(obs, T)
    agg = accumulate(snaps, obsdd, T, with_blend=False)
    W = weights(agg)
    # backtest: weights learned on the older 60% of the newest snapshots, scored on the newer 40%
    recent = snaps[-BACKTEST_SNAPS:]
    cut = int(len(recent) * 0.6)
    back = None
    split = None
    if len(recent) >= 20:
        train, test = recent[:cut], recent[cut:]
        W_tr = weights(accumulate(train, obsdd, T))
        std_ag = accumulate(test, obsdd, T, with_blend=True)
        skl_ag = accumulate(test, obsdd, T, with_blend=True, W=W_tr)
        back = {m: {r: {} for r in C.REG} for m in C.MODES}
        for (mode, reg, mk, w), a in std_ag.items():
            if mk != "blend" or a[0] < 10:
                continue
            b = skl_ag.get((mode, reg, "blend", w))
            if b:
                back[mode][reg][str(w)] = {"n": int(a[0]), "standard": [a[2] / a[0], a[5] / a[0]], "skill": [b[2] / b[0], b[5] / b[0]]}
        split = {"train": [train[0]["start"], train[-1]["start"]], "test": [test[0]["start"], test[-1]["start"]]}
    agg_b = accumulate(recent, obsdd, T, with_blend=True)
    for k, v in agg_b.items():
        if k[2] == "blend":
            agg[k] = v
    out = dict(T=T.isoformat(), run=dt.datetime.now(dt.timezone.utc).isoformat(), n_snaps=len(snaps), first=snaps[0]["start"], last=snaps[-1]["start"],
               min_n=MIN_N, stats=summarize(agg), weights=PRE.clean(W), backtest=back, split=split)
    (C.DATA / "score.json").write_text(json.dumps(PRE.clean(out)))
    return out
