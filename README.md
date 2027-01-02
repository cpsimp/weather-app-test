# Degree-Day Desk

Weather forecast models turned into heating and cooling degree-days (HDD / CDD) for PJM, NYISO, ERCOT and US gas demand.

App: https://weather-app-test-25tbzpuifqjnjznzd6v3t8.streamlit.app/

## How it fits together

| Part | What it does |
|---|---|
| `snapshot.py` | Runs in GitHub Actions 4 times a day. Downloads every model once per city, saves a snapshot, then updates observations, the scorecard, extras and (daily) the maps. `data/job.json` records how each step went. |
| `build_normals.py` | Static data: normals and 1991-to-date history. Pulled once, stored in the repo, and topped up monthly. |
| `tools/fit_load.py` | Fits GW load to degree-days and writes `data/load_fit.json`. Run by hand about once a quarter with a load file that is not stored here (the script says what it needs). |
| `app.py`, `views/` | The Streamlit pages. They read the saved files and only download live when one is missing or out of date. |
| `ddd/` | Shared code. `core` models and blending, `runs` run-vs-run matching, `trader` gas and power tools, `score` scorecard, `load` GW from degree-days, `maps`, `hist`, `analog`. |

## Run it

    pip install -r requirements.txt
    streamlit run app.py

## Test it

    pip install pytest
    pytest

The tests use a fake Open-Meteo, so they need no network and use no quota.

If numbers look wrong, open the **Status** page first.
