import datetime as dt
import pandas as pd, plotly.graph_objects as go, streamlit as st
import streamlit.components.v1 as components
from ddd import core as C, ui

st.set_page_config(page_title="Forecast", page_icon="🌤️", layout="wide")
ui.theme()
st.title("🌤️ Forecast")

CITY = {(39.95, -75.16): "Philadelphia", (39.96, -83.00): "Columbus", (41.88, -87.63): "Chicago", (40.73, -74.17): "Newark", (38.90, -77.04): "Washington DC",
        (37.54, -77.44): "Richmond", (39.04, -77.49): "Ashburn", (36.85, -76.29): "Norfolk", (40.71, -74.01): "New York", (42.65, -73.76): "Albany",
        (32.78, -96.80): "Dallas", (29.76, -95.37): "Houston", (33.75, -84.39): "Atlanta"}
WMO = {0: ("☀️", "Clear"), 1: ("🌤️", "Mostly clear"), 2: ("⛅", "Partly cloudy"), 3: ("☁️", "Overcast"), 45: ("🌫️", "Fog"), 48: ("🌫️", "Fog")}
for codes, v in (((51, 53, 55), ("🌦️", "Drizzle")), ((56, 57, 66, 67), ("🌧️", "Freezing rain")), ((61, 63, 65, 80, 81, 82), ("🌧️", "Rain")),
                 ((71, 73, 75, 77, 85, 86), ("❄️", "Snow")), ((95, 96, 99), ("⛈️", "Thunderstorm"))):
    for c in codes:
        WMO[c] = v
wmo = lambda c: WMO.get(int(c or 0), ("🌡️", "—"))


@st.cache_data(ttl=900, show_spinner="Loading forecast…")
def fx(lat, lon):
    return C.get(C.FCST, dict(latitude=lat, longitude=lon, temperature_unit="fahrenheit", wind_speed_unit="mph", precipitation_unit="inch", timezone="auto", forecast_days=16,
                              current="temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,wind_gusts_10m,weather_code",
                              hourly="temperature_2m,precipitation_probability,wind_gusts_10m",
                              daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum,precipitation_probability_max,wind_gusts_10m_max"))


regs = list(C.REG)
reg = st.pills("Region", regs, default="PJM RTO", label_visibility="collapsed") or "PJM RTO"
cities = [(p[0], p[1], CITY.get((p[0], p[1]), f"Point {i + 1}")) for i, p in enumerate(C.REG[reg]["pts"])]
city = st.pills("City", [c[2] for c in cities], default=cities[0][2], key=f"city_{reg}", label_visibility="collapsed") or cities[0][2]
lat, lon, _ = next(c for c in cities if c[2] == city)
t_now, t_map = st.tabs(["Now & outlook", "Weather map"])

with t_now:
    try:
        j = fx(lat, lon)
        cur, d, h = j["current"], j["daily"], j["hourly"]
        em, tx = wmo(cur["weather_code"])
        st.markdown(f"""<div class='ddd-hero'><div style='font-size:.85rem;opacity:.7'>{city} · {reg} · as of {cur['time'][11:]} local</div>
<div style='display:flex;align-items:center;gap:18px;margin-top:6px'><div style='font-size:3.4rem'>{em}</div>
<div><div style='font-size:3.2rem;font-weight:700;line-height:1'>{cur['temperature_2m']:.0f}°</div>
<div style='opacity:.8'>{tx} · feels like {cur['apparent_temperature']:.0f}° · H {d['temperature_2m_max'][0]:.0f}° / L {d['temperature_2m_min'][0]:.0f}°</div></div></div>
<div style='margin-top:10px;opacity:.8;font-size:.85rem'>Wind {cur['wind_speed_10m']:.0f} mph (gusts {cur['wind_gusts_10m']:.0f}) · Humidity {cur['relative_humidity_2m']:.0f}%</div></div>""", unsafe_allow_html=True)

        st.subheader("Next 48 hours")
        n = 48
        fig = go.Figure()
        fig.add_bar(x=h["time"][:n], y=h["precipitation_probability"][:n], name="Precip %", yaxis="y2", marker_color="rgba(56,189,248,.35)")
        fig.add_scatter(x=h["time"][:n], y=h["temperature_2m"][:n], name="Temp °F", line=dict(color="#fb923c", width=3))
        fig.add_scatter(x=h["time"][:n], y=h["wind_gusts_10m"][:n], name="Gusts mph", line=dict(color="#a3e635", width=1.5, dash="dot"))
        fig.update_layout(height=330, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.2),
                          yaxis2=dict(overlaying="y", side="right", range=[0, 100], showgrid=False, title="%"))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("16-day outlook")
        cards = ""
        for i, ds in enumerate(d["time"]):
            e, _ = wmo(d["weather_code"][i])
            day = dt.date.fromisoformat(ds)
            sn, pr, g = d["snowfall_sum"][i] or 0, d["precipitation_sum"][i] or 0, d["wind_gusts_10m_max"][i] or 0
            extra = f"❄️ {sn:.1f} in" if sn >= 0.1 else (f"💧 {pr:.2f} in" if pr >= 0.05 else "&nbsp;")
            warn = " ddd-warn" if (sn >= 3 or d["temperature_2m_min"][i] <= 15 or d["temperature_2m_max"][i] >= 95 or g >= 45) else ""
            name = "Today" if i == 0 else f"{day:%a}"
            cards += (f"<div class='ddd-day{warn}'><div class='dn'>{name}</div><div class='dd'>{day:%b %d}</div><div class='de'>{e}</div>"
                      f"<div class='dh'>{d['temperature_2m_max'][i]:.0f}°</div><div class='dl'>{d['temperature_2m_min'][i]:.0f}°</div><div class='dx'>{extra}</div></div>")
        st.markdown(f"<div class='ddd-strip'>{cards}</div>", unsafe_allow_html=True)
        st.caption("Amber outline = snow ≥3 in, low ≤15°F, high ≥95°F or gusts ≥45 mph. Source: Open-Meteo.")

        df = pd.DataFrame({"Date": d["time"], "High °F": d["temperature_2m_max"], "Low °F": d["temperature_2m_min"], "Precip in": d["precipitation_sum"],
                           "Snow in": d["snowfall_sum"], "Precip %": d["precipitation_probability_max"], "Max gust mph": d["wind_gusts_10m_max"]})
        with st.expander("Daily table / download"):
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Download CSV", df.to_csv(index=False), file_name=f"{city.replace(' ', '_')}_forecast.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Forecast unavailable: {e}")

with t_map:
    ov = st.pills("Layer", ["temp", "wind", "gust", "rain", "snowcover", "clouds", "radar"], default="temp", key="ov", label_visibility="collapsed") or "temp"
    pr = st.segmented_control("Model", ["ecmwf", "gfs"], default="ecmwf", key="pr", label_visibility="collapsed") or "ecmwf"
    src = (f"https://embed.windy.com/embed2.html?lat={lat}&lon={lon}&detailLat={lat}&detailLon={lon}&width=650&height=520&zoom=6&level=surface"
           f"&overlay={ov}&product={pr}&menu=&message=true&marker=true&calendar=now&type=map&location=coordinates&metricWind=mph&metricTemp=%C2%B0F")
    components.iframe(src, height=540)
    st.caption("Interactive map from Windy.com. Use the play bar inside the map to step through forecast hours.")
