"""Run by GitHub Actions: save all model daily series, write alerts vs the previous snapshot, then precompute extras and the model scorecard."""
import datetime as dt, json, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ddd import core as C, runs as R, pre as PRE, score as SC, hist as HI, maps as MP

KEEP = 150


def one(job):
    reg, mk, start = job
    try:
        times, T = C.fetch_raw_members(reg, mk, start)
        res, odds = {}, {}
        for md in C.MODES:
            Tw, H, Cd = C.weigh(T, C.wvec(reg, md))
            daily, _ = C.stats(times, Tw, H, Cd, C.MODELS[mk][1])
            if daily.empty:
                raise RuntimeError("empty series")
            res[md] = {k: [round(r.hdd, 2), round(r.cdd, 2)] for k, r in daily.iterrows()}
            if mk in PRE.ODDS_MODELS:
                odds[md] = PRE.member_periods(Tw, H, Cd)
        return reg, mk, res, odds, None
    except Exception as e:
        return reg, mk, None, None, f"{reg}/{mk}: {e}"


def main():
    start, now = C.today_est(), dt.datetime.now(dt.timezone.utc)
    (C.DATA / "snap2").mkdir(parents=True, exist_ok=True)
    (C.DATA / "normals" / "city").mkdir(parents=True, exist_ok=True)
    prev_names = C.list_snaps()
    prev = C.load_snap(prev_names[-1]) if prev_names else None
    out, errs = {md: {r: {} for r in C.REG} for md in C.MODES}, []
    odds = {md: {r: {} for r in C.REG} for md in C.MODES}
    with ThreadPoolExecutor(4) as ex:
        for reg, mk, m, od, err in ex.map(one, [(r, mk, start) for r in C.REG for mk in C.MODELS]):
            print(reg, mk, "ok" if m else err, flush=True)
            if m:
                for md, v in m.items():
                    out[md][reg][mk] = v
                for md, v in (od or {}).items():
                    odds[md][reg][mk] = v
            else:
                errs.append(err)
    runs = {mk: dict(zip(("init", "src"), (i.isoformat(), src))) for mk in C.MODELS for i, src in [R.label_init(mk, now)]}
    snap = dict(ver=2, run=now.isoformat(), start=start.isoformat(), data=out, errors=errs, runs=runs)
    name = f"{now:%Y-%m-%d_%H%M}"
    (C.DATA / "snap2" / f"{name}.json").write_text(json.dumps(snap))
    for old in C.list_snaps()[:-KEEP]:
        (C.DATA / "snap2" / f"{old}.json").unlink()
    for c in C.missing_city_norms()[:4]:  # a few cities per run keeps the heavy archive calls manageable (one city = 30 years of daily data)
        try:
            C.fetch_city_norm(c, fetch=True)
            time.sleep(5)
        except Exception as e:
            errs.append(f"norm {c}: {e}")
    alerts = C.rev_alerts(snap, prev) if prev and prev.get("ver") == 2 else []
    (C.DATA / "alerts.json").write_text(json.dumps(dict(run=snap["run"], alerts=alerts)))
    body = Path("alert_body.md")
    if alerts:
        body.write_text("Wk1-2 blend shift vs prior run (threshold %s deg-days)\n\n" % C.ALERT_THR + "\n".join(f"- **{a['region']}** {a['metric']} {a['rev']:+.1f}" for a in alerts))
    elif body.exists():
        body.unlink()
    print("saved", name, "errors:", errs[:5], flush=True)

    # ---- everything below is best-effort: a failure never loses the snapshot saved above
    try:
        PRE.write_odds(odds, start, now)
        print("pre odds ok", flush=True)
    except Exception:
        traceback.print_exc()
    obs = None
    try:
        names = C.list_snaps()
        first = dt.date.fromisoformat(C.load_snap(names[0])["start"]) if names else start
        since = min(first, start - dt.timedelta(days=45))
        obs = PRE.fetch_obs(start, since)
        PRE.write_obs(obs)
        print("obs ok", since, flush=True)
    except Exception:
        traceback.print_exc()
    try:
        print("extras", PRE.build_extras(start, now), flush=True)
    except Exception:
        traceback.print_exc()
    try:
        if obs:
            sc = SC.build(start, obs)
            print("score ok", sc["n_snaps"], "snapshots", flush=True)
    except Exception:
        traceback.print_exc()
    try:
        if MP.due(now):
            print("maps", MP.build(start, now), flush=True)
            print("maps extra", MP.build_extra(start), flush=True)
    except Exception:
        traceback.print_exc()
    try:
        print("maps normals", MP.norm_step(), flush=True)
    except Exception:
        traceback.print_exc()
    try:
        done, left = HI.build_step(start)
        HI.indices_step(start)
        print("history: built", done, "left", left, flush=True)
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
