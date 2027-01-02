"""Run by GitHub Actions: save all model daily series, write alerts vs the previous snapshot, then precompute extras and the model scorecard."""
import datetime as dt, json, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from ddd import core as C, runs as R, pre as PRE, score as SC, maps as MP, spread as SP

KEEP = 150


MODEL_MINUTES, JOB_MINUTES = 25, 45  # time budgets; the workflow kills the job (and loses everything) at 60


def one(job):
    """One model for every region: each city is downloaded once, then weighted region by region."""
    mk, start = job
    out, errs = {}, []
    times, city, err = C.fetch_city_members(mk, start)
    for reg in C.REG:
        try:
            miss = [c for c in C.cities(reg) if c not in city]
            if miss:
                raise RuntimeError(f"missing {', '.join(miss)} ({str(err)[:120]})")
            T = np.stack([city[c] for c in C.cities(reg)])
            r = {}
            for md in C.MODES:
                Tw, H, Cd = C.weigh(T, C.wvec(reg, md))
                daily, weeks = C.stats(times, Tw, H, Cd, C.MODELS[mk][1])
                if daily.empty:
                    raise RuntimeError("empty series")
                r[md] = dict(daily={k: [round(x.hdd, 2), round(x.cdd, 2)] for k, x in daily.iterrows()}, weeks=weeks,
                             odds=PRE.member_periods(Tw, H, Cd) if mk in PRE.ODDS_MODELS else None,
                             members=(list(times), (Tw, H, Cd)) if mk in SP.MODELS else None)
            out[reg] = r
        except Exception as e:
            errs.append(f"{reg}/{mk}: {e}")
    return mk, out, errs, isinstance(err, C.QuotaError)


def main():
    start, now = C.today_est(), dt.datetime.now(dt.timezone.utc)
    (C.DATA / "snap2").mkdir(parents=True, exist_ok=True)
    (C.DATA / "normals" / "city").mkdir(parents=True, exist_ok=True)
    prev_names = C.list_snaps()
    prev = C.load_snap(prev_names[-1]) if prev_names else None
    t0 = time.time()
    C.JOB["deadline"] = t0 + MODEL_MINUTES * 60
    blank = lambda: {md: {r: {} for r in C.REG} for md in C.MODES}
    out, odds, weeks, members, errs, quota = blank(), blank(), blank(), blank(), [], False
    with ThreadPoolExecutor(2) as ex:  # two at a time: more than that makes Open-Meteo throttle us
        for mk, regs, er, q in ex.map(one, [(mk, start) for mk in C.MODELS]):
            print(mk, f"{len(regs)}/{len(C.REG)} regions", *er, flush=True)
            errs += er
            quota |= q
            for reg, r in regs.items():
                for md, v in r.items():
                    out[md][reg][mk], weeks[md][reg][mk] = v["daily"], v["weeks"]
                    if v["odds"]:
                        odds[md][reg][mk] = v["odds"]
                    if v["members"]:
                        members[md][reg][mk] = v["members"]
    if not any(out["load"].values()):
        raise SystemExit("no model data at all: " + "; ".join(errs[:3]))  # fail loudly rather than save an empty snapshot
    C.JOB["deadline"] = t0 + JOB_MINUTES * 60
    runs = {mk: dict(zip(("init", "src"), (i.isoformat(), src))) for mk in C.MODELS for i, src in [R.label_init(mk, now)]}
    snap = dict(ver=2, run=now.isoformat(), start=start.isoformat(), data=out, errors=errs, runs=runs)
    name = f"{now:%Y-%m-%d_%H%M}"
    (C.DATA / "snap2" / f"{name}.json").write_text(json.dumps(snap))
    for old in C.list_snaps()[:-KEEP]:
        (C.DATA / "snap2" / f"{old}.json").unlink()
    alerts = C.rev_alerts(snap, prev) if prev and prev.get("ver") == 2 else []
    (C.DATA / "alerts.json").write_text(json.dumps(dict(run=snap["run"], alerts=alerts)))
    body = Path("alert_body.md")
    if alerts:
        body.write_text("Wk1-2 blend shift vs prior run (threshold %s deg-days)\n\n" % C.ALERT_THR + "\n".join(f"- **{a['region']}** {a['metric']} {a['rev']:+.1f}" for a in alerts))
    elif body.exists():
        body.unlink()
    print("saved", name, "errors:", errs[:5], flush=True)

    # ---- everything below is best-effort and independent: a failure never loses the snapshot saved above, or the other steps
    def obs_and_score():
        names = C.list_snaps()
        since = min(dt.date.fromisoformat(C.load_snap(names[0])["start"]), start - dt.timedelta(days=45))
        try:
            prev_obs = json.loads((C.DATA / "obs.json").read_text())
        except Exception:
            prev_obs = None
        obs = PRE.fetch_obs(start, since, prev_obs)
        PRE.write_obs(obs)
        return f"since {since}, {SC.build(start, obs)['n_snaps']} snapshots scored"

    def maps():
        return f"{MP.build(start, now)} {MP.build_extra(start)}" if MP.due(now) else "not due"

    steps = [("odds", lambda: PRE.write_odds(odds, start, now), False), ("weeks", lambda: PRE.write_weeks(weeks, start, now), False),
             ("spread", lambda: PRE.write_spread(members, start, now), False),
             ("observed + scorecard", obs_and_score, True), ("extras", lambda: PRE.build_extras(start, now), True), ("maps", maps, True)]
    status = {}
    for step, fn, downloads in steps:
        if downloads and quota:  # only a used-up quota stops the downloads; a few timeouts must not
            status[step] = "skipped: Open-Meteo quota or time budget used up"
        else:
            try:
                status[step] = f"ok {fn() or ''}".strip()
            except Exception as e:
                traceback.print_exc()
                quota |= isinstance(e, C.QuotaError)
                status[step] = f"failed: {str(e)[:120]}"
        print(step, status[step], flush=True)
    (C.DATA / "job.json").write_text(json.dumps(dict(run=now.isoformat(), minutes=round((time.time() - t0) / 60, 1), steps=status)))


if __name__ == "__main__":
    main()
