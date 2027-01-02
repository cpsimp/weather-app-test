"""Degree-Day Desk: router. Every page lives in views/; shared code in ddd/."""
import streamlit as st

st.set_page_config(page_title="Degree-Day Desk", page_icon="🌡️", layout="wide")
from ddd import ui  # noqa: E402

ui.theme()
ui.init_state()

P = st.Page
pages = {
    "Desk": [P("views/today.py", title="Today", icon="🏠", default=True),
             P("views/models.py", title="Models", icon="📊"),
             P("views/run_compare.py", title="Run vs Run", icon="🔁"),
             P("views/scorecard.py", title="Scorecard", icon="🎯")],
    "Trader": [P("views/trader_tools.py", title="Trader tools", icon="⚡")],
    "Weather": [P("views/lab.py", title="Weather Lab", icon="🔬"),
                P("views/forecast.py", title="Forecast", icon="🌤️"),
                P("views/analogs.py", title="Analogs", icon="🕰️"),
                P("views/maps.py", title="Maps", icon="🗺️")],
    "Reference": [P("views/summary.py", title="Summary", icon="🖨️"),
                  P("views/guide.py", title="Guide", icon="📖"),
                  P("views/status.py", title="Status", icon="🩺")],
}
try:
    pg = st.navigation(pages, position="top")  # top menu: works on a phone, no hidden sidebar
except TypeError:
    pg = st.navigation(pages)  # older Streamlit: sidebar menu
ui.sync_url()
ui.freshness()
pg.run()
