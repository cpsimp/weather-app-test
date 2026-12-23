"""Run by GitHub Actions: save all model daily series + write alerts vs the previous snapshot."""
import datetime as dt, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ddd import core as C, runs as R

KEEP = 150


def one(job):
    reg, mk, start = job
    try:
        d, _ = C.fetch_model(reg, mk, start)
        return reg, mk, {k: [round(r.hdd, 2), round(r.cdd, 2)] for k, r in d.iterrows()}, None
    except Exception as e:
        return reg, mk, None, f"{reg}/{mk}: {e}"


def main():
    start, now = C.today_est(), dt.datetime.now(dt.timezone.utc)
    (C.DATA / "snapshots").mkdir(parents=True, exist_ok=True)
    (C.DATA / "normals").mkdir(parents=True, exist_ok=True)
    prev_names = C.list_snaps()
    out, errs = {r: {} for r in C.REG}, []
    with ThreadPoolExecutor(4) as ex:
        for reg, mk, m, err in ex.map(one, [(r, mk, start) for r in C.REG for mk in C.MODELS]):
            print(reg, mk, "ok" if m else err, flush=True)
            if m:
                out[reg][mk] = m
            else:
                errs.append(err)
    runs = {mk: dict(zip(("init", "src"), (i.isoformat(), src))) for mk in C.MODELS for i, src in [R.label_init(mk, now)]}
    snap = dict(run=now.isoformat(), start=start.isoformat(), data=out, errors=errs, runs=runs)
    name = f"{now:%Y-%m-%d_%H%M}"
    (C.DATA / "snapshots" / f"{name}.json").write_text(json.dumps(snap))
    for old in C.list_snaps()[:-KEEP]:
        (C.DATA / "snapshots" / f"{old}.json").unlink()
    missing = [r for r in C.REG if not (C.DATA / "normals" / (r.replace(" ", "_") + ".json")).exists()]
    for r in missing[:3]:  # a few regions per run keeps the heavy archive calls manageable
        try:
            C.fetch_norm(r, fetch=True)
            time.sleep(5)
        except Exception as e:
            errs.append(f"norm {r}: {e}")
    alerts = C.rev_alerts(snap, C.load_snap(prev_names[-1])) if prev_names else []
    (C.DATA / "alerts.json").write_text(json.dumps(dict(run=snap["run"], alerts=alerts)))
    body = Path("alert_body.md")
    if alerts:
        body.write_text("Wk1-2 blend shift vs prior run (threshold %s deg-days)\n\n" % C.ALERT_THR + "\n".join(f"- **{a['region']}** {a['metric']} {a['rev']:+.1f}" for a in alerts))
    elif body.exists():
        body.unlink()
    print("saved", name, "errors:", errs[:5])


if __name__ == "__main__":
    main()
