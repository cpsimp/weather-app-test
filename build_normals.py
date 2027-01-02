"""One-time (then monthly) job: every download that only needs to be done once.

  1. per-city 30-year degree-day normals        -> data/normals/city/
  2. 1991-to-date city weather history          -> data/hist/ (also tops up cities more than 10 days stale)
  3. AO / NAO / PNA history and the ONI table   -> data/hist/
  4. daily temperature normals for the Maps page -> data/maps/norm.json

Run the 'build-normals' workflow by hand. If Open-Meteo's daily limit stops it part-way it saves what it has;
run it again after the limit resets (7 pm ET) and it resumes. It also runs on the 1st of each month to top up the history.
"""
import time, datetime as dt
from ddd import core as C, maps as MP, hist as HI


def city_norms():
    todo = C.missing_city_norms()
    print("city normals missing:", len(todo), flush=True)
    for c in todo:
        try:
            C.fetch_city_norm(c, fetch=True)
            print("city normal", c, flush=True)
            time.sleep(15)
        except Exception as e:
            print("city normal FAILED", c, str(e)[:80], flush=True)
            if "daily" in str(e).lower():
                return False
    return True


if __name__ == "__main__":
    T = C.today_est()
    (C.DATA / "normals" / "city").mkdir(parents=True, exist_ok=True)
    ok = city_norms()
    if ok:
        done, left = HI.build_step(T, budget=999, max_seconds=40 * 60)
        print("history: built", done, "left", left, flush=True)
        HI.indices_step(T)
        done, total = MP.norm_step(max_pts=999, pause=12)
        print(f"map normals: {done} of {total}", flush=True)
    else:
        print("Stopped: Open-Meteo daily limit. Run again after 7 pm ET.", flush=True)
