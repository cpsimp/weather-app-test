import pandas as pd, streamlit as st
from ddd import core as C, ui

st.title("📖 Guide: what you're looking at")
st.caption("A plain-English tour of every page, chart and number in the app. Open a section below.")

LAB = {k: v for k, v in C.MODELS.items()}

tabs = st.tabs(["Start here", "Pages", "Models", "Numbers & terms", "Colors & signs", "Data & limits"])

# ------------------------------------------------------------------ start here
with tabs[0]:
    st.subheader("What this app is for")
    st.markdown("""
It tracks **weather forecast models in terms of heating and cooling demand**, so you can see whether the outlook has turned colder or warmer than normal,
how it changed since the last model run, and which weather risks matter for power and gas. Everything is expressed as **degree-days**, the standard shorthand for how much
heating (HDD) or cooling (CDD) people will need.

**How the app is laid out** (the menu runs across the top)
- **Desk:** *Today* (the one-glance page), *Models* (region and model detail with normals), *Run vs Run* (what changed since the last run) and *Scorecard* (which models have actually been right).
- **Trader:** *Trader tools* (storage weeks, odds of exceeding a number, peak-load temperatures, gas freeze-off watch, wind and solar).
- **Weather:** *Weather Lab* (horizons, evolution, anomaly map, season, risk map, brief) *Forecast* (everyday city weather and map) and *Analogs* (past years that looked like now) and *Maps* (forecast maps of HDD/CDD, temperature, snow, precip and gusts).
- **Reference:** *Summary* (printable), this *Guide*, and *Status* (is the data fresh and healthy?).

**Your selections follow you.** Region, HDD/CDD and Weighting are shared, so pick PJM West and CDD once and every page uses them.

**The thin bar at the top of every page** shows data freshness: how long ago the last snapshot ran, and the start time of the latest run for each model
(green = on time, amber = late, red = stale), plus any fetch errors. Check it before trusting a number. *Status* has the detail.

**Links remember your selections.** The address bar follows your region, metric and weighting, so you can bookmark or send a view.

**How "change vs run" is measured.** Only models and dates present in *both* runs are compared, so a model that is late or missing never looks like a forecast change.
A model whose newest run is more than 48 hours behind the others is left out of these comparisons.

**The 30-second workflow:** Today for what moved, Run vs Run to see which models drove it, Trader tools for the gas and power angles, Summary to print or share.

**Three ideas to hold on to**
- **HDD up = colder = more heating demand.** CDD up = hotter = more cooling demand.
- **A run is one model's complete forecast** from one start time (00Z, 06Z, 12Z or 18Z). Comparing runs is how you see change.
- **Ensembles are many forecasts at once** (30 to 50+ members). The spread between them is the model's own uncertainty.
""")

# ------------------------------------------------------------------ pages
with tabs[1]:
    st.subheader("Every page")
    with st.expander("Today", expanded=True):
        st.markdown("""
- **Alerts** from the snapshot job when a region's forecast shifts sharply between runs.
- **Headline:** one sentence for the region you picked: how the next two weeks compare with normal and what changed since the earlier run. A ⚠️ line appears if a model is missing from the latest snapshot.
- **Five cards:** next 7 days, days 8-14 and days 15-28 vs the 30-year normal, the change since the run 12 or 24 hours earlier, and how many models moved each way.
- **Desk strip:** one row per region: next-14-day total, difference from the 30-year normal, change vs the run 12 or 24 hours earlier (same dates), how many models moved colder or milder (more than 3 degree-days counts as a move), and a plain-English read.
- **Gas & power watch:** ConUS Gas storage weeks vs normal, peak gas production exposed to freeze-offs, and PJM wind with any "cold & calm" days. These pull live data, so they load a moment after the top of the page.
""")
    with st.expander("Scorecard"):
        st.markdown("""
Every saved forecast day is later compared with what was observed. Pick a region, metric and weighting, then switch between three views:
- **Model skill:** average miss (mean abs error), bias (positive = too many degree-days) and RMSE for each model by lead week, with sample counts. Green marks the best model per week. A sentence list calls out the largest biases.
- **Blend weights:** the standard weights next to **skill-tuned** weights (half standard, half proportional to 1 / mean-squared-error). A model's weight only moves once it has 40+ scored days in that lead week. Turn on *Skill-tuned* on Today to see the whole outlook with these weights.
- **Backtest:** weights learned on the older 60% of recent snapshots, scored on the newer 40%. Early on there is too little history, so treat it as a sanity check.
""")
    with st.expander("Maps"):
        st.markdown("""Forecast maps of the lower 48, rebuilt once a day by the snapshot job.
- **Weeks 1-2** come from two deterministic models (ECMWF IFS and GFS) on a 1.5° grid; *Blend* is their simple average. Degree-days are base 65°F, summed over the week.
- **Weeks 3-6** are the EC 46-day ensemble mean on a coarser 6° grid, so they are smoother and much less certain.
- **Model diff** shows GFS minus ECMWF: red means GFS is warmer than ECMWF and blue means colder, for every variable (the HDD map is sign-flipped so this holds).
- *All weeks* stacks the weekly maps on one shared color scale so you can see the pattern evolve.
- **Vs normal** (HDD, CDD, temperature) shows the forecast minus the 2011-2025 daily average. It unlocks after the one-time build-normals workflow has stored the normals. On both HDD and CDD, red is warmer than normal and blue is colder.
- **Probability** shows the share of the 51 ECMWF ensemble members that meet a condition: week HDD or CDD above normal, coldest low at or below a temperature, or snowfall at or above an amount.
- **500 mb** shows the upper-air height pattern (ridges and troughs) from ECMWF or GFS, for a week or a single day.
- Maps are interpolated between grid points, so they show the pattern, not exact city values.""")
    with st.expander("Analogs"):
        st.markdown("""
Finds the past years (1991 on) that look most like now, then shows what happened in weeks 3-6. **Match on** chooses what "look like" means:
- **Temperature path:** the last 3 weeks of observed degree-day anomalies plus the next 2 weeks of the blend.
- **AO / NAO / PNA:** the average of each index over the past window and over the forecast window (CPC daily indices since 1950).
- **ENSO:** the Oceanic Niño Index for the same month.
- **Snow & precip:** trailing 30-day snowfall and precipitation in the region (heaviest-weighted cities).
Presets: *Temperature only* (the original method), *Balanced*, *Circulation focus*, or *Custom* sliders.
- **Cards:** average anomaly by week among the analogs and the share that ran colder (HDD) or hotter (CDD) than normal. The base-rate line tells you what a coin flip looks like.
- **Table and Why they matched:** each analog year, its overall match score, how close each ingredient was (0 = identical, about 1 = a typical year-to-year gap), and the actual AO / NAO / PNA, ONI, snow and precip values next to today's.
- **Paths:** cumulative anomaly lines. The white line is now; the lines to its right are what each analog did next.
- **If an ingredient can't be downloaded** (for example the CPC history file), the page says so and matches on the rest.
- **Limits:** no stratosphere, MJO or sea-ice information, a small sample, and a warmer climate than 1991. The spread matters more than the mean.
""")
    with st.expander("Models"):
        st.markdown("""
Pick a region, metric, weighting, a model (or the blend) and which earlier run to compare with. Use the buttons at the top to switch between **Models**, **Events** and **Indices**.

**Models**
- **Top four cards:** weeks 1-2 and weeks 1-5 totals with their change vs the earlier run, plus the difference from the 30-year and 10-year normals.
- **Daily bar chart:** the latest run, day by day. The white dashed line is the earlier run; yellow and green dotted lines are the 30-year and 10-year normal.
- **Weekly table:** *Δ run* = change vs the earlier run over the same dates. *Δ 30Y / Δ 10Y* = forecast minus normal. *P10 / P90* = low and high end of the ensemble members' weekly totals. *Tail %* = share of members that are extreme (cold for HDD, hot for CDD).
- **Models by week grid:** every model's weekly total against the blend. Blue = colder than the blend, orange = milder (reversed for CDD).
- **Load impact:** turns the change vs the earlier run into an average load change, with a sensitivity fitted to real load (or your own). ConUS Gas has no fit, so type in Bcf/d per degree-day.
- **Load forecast (Today):** daily average and highest-hour GW for PJM, NYISO and ERCOT, fitted to three years of metered load with weekday, holiday and seasonal effects. It is a weather-driven estimate, not the grid operator's forecast.

**Events:** active NWS alerts, a 16-day list of risk days for the worst city in the region, and a table for all regions.

**Indices:** PNA, NAO, AO and ENSO. See *Numbers & terms*.
""")
    with st.expander("Run vs Run"):
        st.markdown("""
Compares each model's **latest run with its own run from exactly 6, 12 or 24 hours earlier**, on identical valid dates.
- A table at the top says which runs are compared. *exact* = the earlier run was found at the right time; *approx* = the closest saved run within 3 hours; *none yet* = that older run isn't saved.
- **Short range:** 15 days, daily: the latest values, then the change vs the earlier run per model, plus the average and spread.
- **Long range:** Monday-to-Sunday weeks, shown only if all 7 days exist in both runs.
""")
    with st.expander("Trader tools"):
        st.markdown("""
Choose a tool with the buttons at the top; only that tool loads its data.
- **Storage weeks:** degree-days for each EIA storage week (Saturday to Friday, reported the following Thursday) and for this and next month. Past days are observed weather, future days are the blended forecast, and normals are summed over the same covered days only.
- **Odds:** pick a period and a threshold; see the share of ensemble members above it, P10 / median / P90, and a histogram with the normal marked. These are the models' own odds, not a calibrated probability.
- **Peak temps:** daily lows (HDD view) or highs (CDD view) from the ensemble with the P10-P90 band and the single most extreme member. Winter peak load follows the cold morning, not the daily average.
- **Gas freeze watch:** 16-day forecast lows for seven gas basins against a per-basin **onset** temperature (where freeze-offs typically start) and **severe** temperature (where losses typically get large), with a heat map, Bcf/d exposed per day, and the longest run of days at or below onset. Thresholds and Bcf/d are my estimates (only the Permian range is directly from published analysis); the table is editable. Duration, wind, ice and power outages matter as much as the number.
- **Wind & solar:** ensemble capacity factors for PJM or ERCOT at representative generation areas. Wind uses 100 m wind speed through a generic turbine curve; solar uses surface radiation. Pairs the next 10 days with blended HDD or CDD and flags **cold & calm** (HDD 35+ with mean wind CF under 20%) or **hot & calm** days. Capacity and site weights are approximate and editable; use it as a relative signal.
""")
    with st.expander("Weather Lab"):
        st.markdown("""
- **Horizons:** average degree-days per day for short (D1-7), medium (D8-15), extended (D16-35) and long (D36-46) ranges, model by model. The *Spread* row is the gap between highest and lowest model: big spread = low confidence there.
- **Evolution:** how a chosen target week's forecast has changed run after run. Each point is one distinct model run; the dotted line is the normal. Use *Run history* to widen the window.
- **Anomaly map:** a heat strip per region over the next 35 days showing forecast minus normal. Blue = colder than normal, orange/red = milder (flipped for CDD).
- **Season:** cumulative degree-days from the season start (Oct 1 for HDD, May 1 for CDD) with actual weather so far, the forecast, and the 30Y/10Y normal paths.
- **Risk map:** regions by day, darker where several risk factors stack up. Tap a cell for detail.
- **Brief:** a copy-and-paste text summary of every region, with the change vs the same cycle 24 hours earlier.
""")
    with st.expander("Forecast"):
        st.markdown("""
Everyday weather for a region and one of its cities: **current conditions**, the **next 48 hours**, a **16-day outlook** (amber outline = a risk day), a CSV download, and a **Windy map** you can scrub through time.
Source is Open-Meteo's single deterministic forecast, which is different from the ensemble data used elsewhere.
""")
    with st.expander("Summary"):
        st.markdown("""
A one-page, printable read.
- **HDD and CDD tables by region:** week 1 (days 1-7), week 2 (days 8-14) and weeks 3-5 from the blend, each vs the normal, plus the 14-day change vs the earlier run.
- **Ensemble spread & outlier risk:** pick a region and metric. Weekly P10 / mean / P90, a 15-day fan chart, and written flags where a model's members lean unusually cold or warm.
- **All regions P10 / P90** using GEFS and EC ENS, and **weather risks** with NWS alert counts.
- **Print / download:** *Print this page* opens the print dialog; *Download printable page* saves a clean black-on-white HTML file you can open and share from a phone.
""")
    with st.expander("Status"):
        st.markdown("""
Is the data healthy? Shows the age of the last snapshot, each model's latest run and whether it's on time, which region/model fetches have been failing, how many city normals have downloaded, the last alert check,
and the city weights for each region. Buttons clear the cache, test whether Open-Meteo is reachable, and open the GitHub Actions page.
""")

# ------------------------------------------------------------------ models
with tabs[2]:
    st.subheader("The models")
    rows = []
    desc = {
        "ecens": ("European ensemble (ECMWF), 51 members", "Generally the most skilful medium-range ensemble."),
        "aifs": ("ECMWF's AI model ensemble", "Fast, newer, useful as an independent cross-check."),
        "gefs": ("US ensemble (NOAA GFS), 31 members", "Longest daily range of the ensembles; can run cold or warm biased at times."),
        "geps": ("Canadian ensemble (GEM), 21 members", "Third opinion for weeks 1-4."),
        "icon": ("German ensemble (DWD ICON)", "Short range only, good for days 1-7."),
        "ukmo": ("UK Met Office ensemble", "Short range only."),
        "ec46": ("ECMWF extended-range (46 days)", "Only source past about day 35. Smoother: treat as a trend, not a daily forecast."),
    }
    for k, v in LAB.items():
        rows.append({"Model": v[0], "Daily range": f"{v[1]} days", "What it is": desc[k][0], "Notes": desc[k][1]})

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("""
**Short vs long range.** Days 1-7 have the most models and the most confidence. Days 8-15 are still useful but ensembles spread out.
Past day 15 only GEFS, GEPS and EC 46d reach, so weeks 3-6 lean on fewer models and carry less certainty.

**The blend.** The "Blend" is a weighted average of the available models, with weights that change by lead week and are renormalised over whichever models cover that week:
""")
    wt = pd.DataFrame({f"Wk{w}": {C.MODELS[m][0]: C.WT[w].get(m) for m in C.MODELS} for w in C.WT}).T
    st.dataframe(wt.style.format("{:.0%}", na_rep="·"), width="stretch")
    st.markdown("""
**Runs and cycles.** Models start fresh forecasts at fixed times (00Z/12Z for most; 00Z/06Z/12Z/18Z for GEFS and AIFS). Z means UTC; 00Z is 7 pm Eastern (8 pm in summer),
12Z is 7 am. A new run appears in the app a few hours after its start time. The app saves a snapshot four times a day and compares like with like (12Z vs 12Z, or 00Z vs 12Z).

**Regions and weighting.** Every region is a set of cities. A **Weighting** switch at the top of each page (it follows you between pages) picks how they are combined:
- **Load-weighted:** cities weighted by where demand is. PJM, NYISO and ERCOT use each zone's share of winter electric load (Dec-Feb averages from Grid Status), mapped to the nearest city. ConUS Gas uses each state's residential and commercial gas deliveries (EIA 2024), mapped to nearest cities. The exact shares are on the Status page.
- **Population-weighted:** more cities weighted by approximate metro population (PJM RTO uses 11 cities from Chicago to Richmond; ConUS Gas uses 14 big metros coast to coast).
- In both, degree-days are calculated **city by city and then weighted**, not by averaging temperatures first. That matters: a 20°F city and an 80°F city average to 50°F (15 HDD), but the true weighted HDD is 22.5.
- Normals are built the same way, from each city's own 30-year and 10-year history, so forecast and normal always match.
- Population weights are rough 2020-era metro figures, not an official dataset.
""")

# ------------------------------------------------------------------ numbers
with tabs[3]:
    st.subheader("Numbers and terms")
    st.markdown("""
**HDD / CDD (heating / cooling degree-days).** For one day: HDD = how many °F the day's mean temperature is *below* 65; CDD = how many °F it is *above* 65. A 40°F day is 25 HDD; an 80°F day is 15 CDD.
Weekly numbers are the sum of the seven days. Higher HDD in winter = colder = more demand for heat.

**Normal (30Y / 10Y).** Average degree-days for that calendar day over 1991-2020 (30Y) or the last 10 years (10Y). The 10Y reflects recent warming. *Δ 30Y* of +20 HDD means 20 degree-days colder than the 30-year normal over that period.

**Δ run (change vs earlier run).** Latest run minus the same model's earlier run, added over the *same valid dates*. A positive HDD change = the forecast got colder. If either run is missing any of the dates, the cell is blank rather than guessed.

**Week 1, 2, 3...** On the main page, weeks are consecutive 7-day blocks from the model start date. On *Summary*, Wk1 = the next 7 days from today. On *Run vs Run*, weeks are Monday to Sunday. Check the page's caption if the exact boundary matters.

**Ensemble member.** One of the individual forecasts inside an ensemble (for example one of EC's 51). Members start from slightly different conditions, so their spread shows uncertainty.

**P10 / P90.** The 10th and 90th percentile across members: 10% of members are lower than P10 and 10% are higher than P90. About 80% of members fall between them, so it is the *plausible range*, not the min and max.

**Tail %.** Share of members that are extreme in the direction that matters (cold for HDD, hot for CDD). Higher than about 10-15% suggests risk is skewed that way.

**Outlier / skew flags (Summary).** A model is flagged when 20% or more of its members sit in the pooled cold or warm tail (about 10% is normal), or when one member is far outside its own ensemble. It does **not** mean that member will verify; it means a future run could shift in that direction if more members join it.

**Model split.** Two models more than 3°F apart on the weekly mean temperature. One of them is probably going to move toward the other.

**Risk days.** A day is flagged when a city in the region has snow of 3 inches or more, a low of 15°F or lower, a high of 95°F or higher, gusts of 45 mph or more, or rain of 2 inches or more. Extreme versions (8 inches of snow, 5°F, 100°F) are called out in capitals.

**NWS alerts.** Active National Weather Service warnings and advisories for the states in that region, counted by distinct type.

**Teleconnection indices (Indices tab).**
- **PNA** (Pacific/North American): positive tends to bring a ridge in the West and trough in the East, so a colder East.
- **NAO** (North Atlantic Oscillation): negative tends to mean blocking and a colder East.
- **AO** (Arctic Oscillation): negative lets cold Arctic air spill south.
- So **PNA+, NAO-, AO- together favour a colder Eastern US**, and the reverse favours milder. The app labels each reading "colder East", "milder East" or "neutral". This is a hint about pattern, not a forecast.
- **ENSO / ONI:** the Pacific El Niño / La Niña state. +0.5 or higher is El Niño, -0.5 or lower is La Niña. It nudges the whole season, not individual weeks.
- MJO and EPO are not included.
""")

# ------------------------------------------------------------------ colors
with tabs[4]:
    st.subheader("Colors, signs and conventions")
    st.markdown("""
| You see | It means |
|---|---|
| **Blue** (HDD view) | Colder than the comparison (blend, normal or earlier run) |
| **Orange / red** (HDD view) | Milder than the comparison |
| Colors in the **CDD view** | Reversed: red = hotter, blue = cooler |
| **+ number** in an HDD table | More heating demand: colder |
| **+ number** in a CDD table | More cooling demand: hotter |
| **White dashed line** | The earlier model run |
| **Yellow dotted** / **green dotted** | 30-year / 10-year normal |
| **Grey band** (fan chart) | Where the middle 80% of ensemble members sit (P10 to P90) |
| **Dotted coloured lines** | The most extreme individual members |
| **Amber outline** on a day card | A risk day (snow, cold, heat or wind) |
| **n/a** or **–** | Data missing or not comparable. Nothing is estimated |
""")

# ------------------------------------------------------------------ data
with tabs[5]:
    st.subheader("Where the data comes from, and its limits")
    st.markdown("""
**Sources**
- **Open-Meteo:** ensemble members, the 46-day extended range, the 16-day forecast, and 30-year history for the normals.
- **NWS (weather.gov):** active alerts.
- **NOAA CPC:** PNA, NAO, AO and ENSO indices.
- **Windy:** the embedded weather map.

**How it stays current.** A scheduled GitHub job saves a snapshot of every model and region four times a day (about 02, 08, 14 and 20 UTC) and records which model run each came from.
That history powers *Run vs Run*, *Evolution* and the change columns. The ensemble P10/P90 section on *Summary* is fetched live, so it can differ slightly from the saved snapshots.
Both weightings are saved in every snapshot. The same job also precomputes the heavier panels (odds, peak temperatures, events, indices, wind and solar, gas basins), the observed temperatures, and the model scorecard, so pages open fast. If those files are missing or old, the pages fall back to live downloads. The Status page shows which are fresh. The job can also open an issue on GitHub when the forecast shifts sharply between runs.

**Limits worth knowing**
- A change column is blank until an earlier run exists. After a restart or a gap in snapshots, history takes a day or two to rebuild.
- The data is a **free public feed that can lag the official model release by several hours**. It is a monitoring tool, not a real-time trading feed.
- Run times are read from Open-Meteo when possible; otherwise they are inferred from the usual model schedule and labelled *inferred*.
- Degree-days use a 65°F base and a limited set of cities per region (see Regions and weighting). They approximate, but do not replace, your own weather-normalised load model.
- The standard blend weights are a judgement call. The Scorecard page measures how each model has actually done and can tune them, but only after enough history builds up. Look at the individual models when they disagree.
- Not investment advice.
""")
