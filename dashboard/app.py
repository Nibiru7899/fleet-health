"""Streamlit dashboard: which K trucks should the workshop take, and why?

Talks to the API (API_URL, default http://localhost:8000).
Run locally:  streamlit run dashboard/app.py
"""
import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
CLASS_TEXT = {0: "> 48 steps", 1: "24-48 steps", 2: "12-24 steps", 3: "6-12 steps", 4: "0-6 steps"}

st.set_page_config(page_title="Fleet Health", layout="wide")
st.title("Fleet Health: which trucks should the workshop take?")
st.caption(
    "Simulated fleet: the validation vehicles of the SCANIA Component X dataset (CC BY 4.0) at their last "
    "readout stand in for a live fleet. Costs and workshop capacity are assumptions, not Scania figures."
)


@st.cache_data(ttl=60)
def get(path: str, **params) -> object:
    r = httpx.get(f"{API_URL}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


try:
    health = get("/health")
except httpx.HTTPError as e:
    st.error(f"API not reachable at {API_URL}: {e}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Model", health["model"])
c2.metric("Vehicles in fleet", f"{health['fleet_vehicles']:,}")
c3.metric("Risk factor", health["risk_factor"])

k = st.select_slider("Workshop capacity K (trucks)", options=[10, 25, 50, 100, 250, 500], value=100)
rows = get("/schedule", k=k)
df = pd.DataFrame([
    {
        "rank": i + 1,
        "vehicle_id": r["vehicle_id"],
        "expected cost avoided": r["cost_avoided"],
        "P(fail within 48)": 1 - r["probabilities"]["class_0"],
        "P(fail within 6)": r["probabilities"]["class_4"],
        "act as class": f"{r['service_class']} ({CLASS_TEXT[r['service_class']]})",
        "why (top features)": r["top_reasons"],
    }
    for i, r in enumerate(rows)
])

left, right = st.columns([3, 2])
with left:
    st.subheader(f"Top {k} trucks by expected cost avoided")
    st.dataframe(
        df.style.format({"expected cost avoided": "{:.1f}", "P(fail within 48)": "{:.1%}", "P(fail within 6)": "{:.1%}"}),
        hide_index=True, use_container_width=True, height=520,
    )
with right:
    st.subheader("Expected cost avoided by rank")
    st.line_chart(df.set_index("rank")["expected cost avoided"])
    st.markdown(
        "**How the list is made.** For every truck the model gives the probability of each class "
        "(time left before failure). Leaving a truck alone costs, on average, "
        "`sum_k P(k) * cost(k, predicted 0)`. Servicing it costs the cheapest urgent prediction. "
        "The difference is the cost avoided; the workshop takes the K largest."
    )

st.subheader("Look up one truck")
vid = st.selectbox("vehicle_id", df["vehicle_id"].tolist())
one = next(r for r in rows if r["vehicle_id"] == vid)
st.bar_chart(pd.Series(one["probabilities"], name="probability"))
st.write(f"Predicted class (lowest expected cost): **{one['predicted_class']}** "
         f"({CLASS_TEXT[one['predicted_class']]}). Top features pushing towards failure: {one['top_reasons'] or 'n/a'}.")
