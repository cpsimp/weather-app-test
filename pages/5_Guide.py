import pandas as pd, streamlit as st
from ddd import core as C, ui

st.set_page_config(page_title="Guide", page_icon="📖", layout="wide")
ui.theme()
st.title("📖 Guide: what you're looking at")
st.caption("A plain-English tour of every page, chart and number in the app. Open a section below.")

LAB = {k: v for k, v in C.MODELS.items()}

tabs = st.tabs(["Start here", "Pages", "Models", "Numbers & terms", "Colors & signs", "Data & limits"])

# ------------------------------------------------------------------ start here
with tabs[0]:
    st.subheader("What this app is for")
    st.markdown("""
It tracks **weather forecast models in terms of heating and cooling demand**, so you can see whether the weather outlook has turned
colder or warmer than normal and how it changed since the last model run. Everything is expressed as **degree-days**, the standard
shorthand for how much heating (HDD) or cooling (CDD) people will need.

**The 30-second workflow**
1. **Summary** page: what the blended models say for every region, P10/P90 ranges, and outlier warnings.
2. **Run vs Run** page: did the newest run move colder or warmer than the earlier one, on exactly the same dates?
3. **Main page** (Degree-Day Desk): drill into one region and one model, with 10-year and 30-year normals.
4. **Weather Lab / Forecast**: the context (which weeks are uncertain, season to date, risk days, local forecast).

**Three ideas to hold on to**
- **HDD up = colder = more heating demand.** CDD up = hotter = more cooling demand.
- **A run is one model's complete forecast** from one start time (00Z, 06Z, 12Z or 18Z). Comparing runs is the way to see *change*.
- **Ensembles are many forecasts at once** (30 to 50+ "members"). The spread between them is the model's own uncertainty.
""")

# ------------------------------------------------------------------ pages
with tabs[1]:
    st.subheader("Every page")
    with st.expander("Degree-Day Desk (main page)", expanded=True):
        st.markdown("""
**Sidebar (on a phone, tap the arrows at the top left):** choose **Region**, **Model** (the blend or a single model), **Metric** (HDD or CDD),
and which earlier run to compare with (6h, 12h, 24h or none). *Refresh all data* clears cached data.

**Models tab**
- **Top four cards:** total degree-days for weeks 1-2 and weeks 1-5, each with its change vs the earlier run, plus the difference from the 30-year and 10-year normals for weeks 1-5.
- **Daily bar chart:** the latest run, day by day. The white dashed line is the earlier run. The yellow and green dotted lines are the 30-year and 10-year normal for each calendar day.
- **Weekly table:** one row per 7-day week. *Δ run* = change vs the earlier run over the same dates. *Δ 30Y / Δ 10Y* = forecast minus normal.
  *P10 / P90* = the low and high end of the ensemble members' weekly totals (see Numbers & terms). *Tail %* = share of members that are cold (HDD view) or hot (CDD view) enough to be extreme.
- **Models by week grid:** every model's weekly total side by side against the blend. Blue means that model is colder than the blend, orange milder (reversed for CDD).
  *Δ run Wk1-5* is each model's own change vs its earlier run.
- **Load impact:** type in your own sensitivity (GW per degree-day) to translate the change vs the earlier run into an average load change.

**Desk strip (top of the page):** one row per region from the saved runs: next-14-day degree-days, difference from the 30-year normal, the change vs the run 12 or 24 hours earlier (same dates), and how many models moved colder, milder or stayed flat (more than 3 degree-days counts as a move). The **Read** column puts it in words, and the line under the table names the biggest mover.

**Trader tab**
- **Storage weeks and months:** degree-days for each EIA storage week (Saturday to Friday, reported the following Thursday) and for this and next month. Past days are observed weather, future days are the blended forecast, and the normals are summed over the same covered days only.
- **Odds of exceeding a number:** pick a period and a threshold; the page shows the share of ensemble members above it, P10 / median / P90, and a histogram with the normal marked. These are the models' own odds, not a calibrated probability.
- **Peak-load temperatures:** daily lows (HDD view) or highs (CDD view) from the ensemble, with the P10-P90 band and the single most extreme member. Winter peak load follows the cold morning, not the daily average.
- **Gas production freeze-off watch:** 16-day forecast lows for seven gas basins, compared with a per-basin **onset** temperature (where freeze-offs typically start) and **severe** temperature (where losses typically get large). It shows a heat map, how many Bcf/d of production sits at or below each threshold per day, and a table with the coldest low and the longest run of days at or below onset. The thresholds and Bcf/d figures are my estimates (only the Permian range is directly from published analysis), shown in an editable table. Duration, wind, ice and power outages matter as much as the temperature.

**Events tab:** active **NWS alerts** for the region, a 16-day list of **risk days** (snow, hard cold, heat, wind, heavy rain) for the worst city in the region, and a table of all regions.

**Indices tab:** large-scale patterns (PNA, NAO, AO, ENSO). See *Numbers & terms*.
""")
    with st.expander("Weather Lab"):
        st.markdown("""
- **Horizons:** average degree-days per day for short (D1-7), medium (D8-15), extended (D16-35) and long (D36-46) ranges, model by model. The *Spread* row is the gap between the highest and lowest model: big spread means low confidence in that range.
- **Evolution:** how a chosen target week's forecast has changed run after run. Each point is one distinct model run; the dotted line is the normal. Use the *Run history* buttons to widen the window. A line that keeps trending one way means the forecast is still moving.
- **Anomaly map:** a heat strip for every region over the next 35 days showing forecast minus normal per day. Blue = colder than normal, orange/red = milder (flipped for CDD).
- **Season:** cumulative degree-days from the start of the season (Oct 1 for HDD, May 1 for CDD) with actual weather so far, the forecast, and the 30Y/10Y normal paths.
- **Risk map:** a grid of regions by day, darker where several risk factors stack up (snow, cold, heat, wind, rain). Tap a cell for detail.
- **Brief:** a copy-and-paste text summary of every region, with change vs the same cycle 24 hours earlier.
""")
    with st.expander("Forecast"):
        st.markdown("""
Everyday weather for a region and one of its cities: **current conditions**, the **next 48 hours**, a **16-day outlook** (amber outline = a risk day), a CSV download, and a **Windy map** you can scrub through time.
Source is Open-Meteo's single deterministic forecast, which is different from the ensemble data used elsewhere.
""")
    with st.expander("Wind & Solar"):
        st.markdown("""
Ensemble forecasts of **wind and solar output as capacity factors** for PJM or ERCOT, at representative generation areas rather than cities. Wind uses 100 m wind speed through a generic turbine curve; solar uses surface radiation. Charts show the daily average with the P10-P90 band and the single calmest or dimmest member. The table pairs the next 10 days with blended HDD or CDD and flags **cold & calm** (HDD 35+ and mean wind CF under 20%) or **hot & calm** days. Capacity (GW) and site weights are approximate and editable. Treat it as a relative signal, not an absolute generation forecast.
""")
    with st.expander("Run vs Run"):
        st.markdown("""
Compares each model's **latest run with its own run from exactly 6, 12 or 24 hours earlier**, on identical valid dates.
- A table at the top says which runs are being compared. *exact* means the earlier run was found at the right time; *approx* means the closest saved run within 3 hours; *none yet* means that older run isn't saved.
- **Short range tab:** 15 days, daily. Latest values, then the change vs the earlier run for each model, plus the average and spread across models.
- **Long range tab:** Monday-to-Sunday weeks. A week appears only if all 7 days exist in both runs, so you never compare partial weeks.
""")
    with st.expander("Summary"):
        st.markdown("""
A one-page, printable read.
- **HDD and CDD tables by region:** week 1 (days 1-7), week 2 (days 8-14) and weeks 3-5 totals from the blend, each vs the normal, plus the 14-day change vs the earlier run.
- **Ensemble spread & outlier risk:** pick a region and metric. You get weekly P10 / mean / P90, a 15-day fan chart, and written flags where a model's members lean unusually cold or warm.
- **All regions P10 / P90:** the same range for every region using GEFS and EC ENS.
- **Weather risks:** flagged days and NWS alert counts.
- **Print / download:** *Print this page* opens the print dialog; *Download printable page* saves a clean black-on-white HTML file you can open and share from a phone.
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

    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("""
**Short vs long range.** Days 1-7 have the most models and the most confidence. Days 8-15 are still useful but ensembles spread out.
Past day 15 only GEFS, GEPS and EC 46d reach, so weeks 3-6 lean on fewer models and carry less certainty.

**The blend.** The "Blend" is a weighted average of the available models, with weights that change by lead week and are renormalised over whichever models cover that week:
""")
    wt = pd.DataFrame({f"Wk{w}": {C.MODELS[m][0]: C.WT[w].get(m) for m in C.MODELS} for w in C.WT}).T
    st.dataframe(wt.style.format("{:.0%}", na_rep="·"), use_container_width=True)
    st.markdown("""
**Runs and cycles.** Models start fresh forecasts at fixed times (00Z/12Z for most; 00Z/06Z/12Z/18Z for GEFS and AIFS). Z means UTC; 00Z is 7 pm Eastern (8 pm in summer),
12Z is 7 am. A new run appears in the app a few hours after its start time. The app saves a snapshot four times a day and compares like with like (12Z vs 12Z, or 00Z vs 12Z).

**Regions and weighting.** Every region is a set of cities. A **Weighting** switch at the top of each page (it follows you between pages) picks how they are combined:
- **Load-weighted:** a few cities with hand-picked shares standing in for where demand is (for example PJM RTO = Philadelphia 35%, Columbus 30%, Chicago 35%).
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
Both weightings are saved in every snapshot. The job can also open an issue on GitHub when the forecast shifts sharply between runs.

**Limits worth knowing**
- A change column is blank until an earlier run exists. After a restart or a gap in snapshots, history takes a day or two to rebuild.
- The data is a **free public feed that can lag the official model release by several hours**. It is a monitoring tool, not a real-time trading feed.
- Run times are read from Open-Meteo when possible; otherwise they are inferred from the usual model schedule and labelled *inferred*.
- Degree-days use a 65°F base and a limited set of cities per region (see Regions and weighting). They approximate, but do not replace, your own weather-normalised load model.
- The blend weights are a judgement call, not a verified skill score. Look at the individual models when they disagree.
- Not investment advice.
""")
