# gui_launch_safety.py
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from geopy.distance import geodesic
import pydeck as pdk

# Load data
df = pd.read_csv(r"E:\c drive\Aerospace\neo_2020_2025.csv")
df["close_approach_date"] = pd.to_datetime(df["close_approach_date"], errors="coerce")

# Define launch sites
launch_sites = {
    "Kennedy Space Center (USA)": (28.5721, -80.6480),
    "Baikonur Cosmodrome (Kazakhstan)": (45.9650, 63.3050),
    "Satish Dhawan Space Centre (India)": (13.7199, 80.2304),
    "Guiana Space Centre (ESA)": (5.2360, -52.7760),
    "Jiuquan Satellite Launch Center (China)": (40.9606, 100.2983)
}

st.title("🚀 Asteroid–Launch Safety Advisor (3D Globe)")

# User selects site
site_choice = st.selectbox("Select Launch Site:", list(launch_sites.keys()))
site_coords = launch_sites[site_choice]

# User selects start date
start_date = st.date_input("Select a start date:", datetime.today().date())
start_date = pd.Timestamp(start_date)
future_limit = start_date + pd.Timedelta(days=90)  # dynamic 90-day window

# Filter next 90 days from chosen date
future_df = df[
    (df["close_approach_date"] >= start_date) &
    (df["close_approach_date"] <= future_limit)
].copy()

# Assign mock impact coordinates (since dataset doesn’t have lat/lon impacts)
np.random.seed(42)
future_df["impact_lat"] = np.random.uniform(-90, 90, size=len(future_df))
future_df["impact_lon"] = np.random.uniform(-180, 180, size=len(future_df))

# Compute distance to launch site
def compute_distance(row):
    return geodesic(site_coords, (row["impact_lat"], row["impact_lon"])).km

future_df["distance_to_site_km"] = future_df.apply(compute_distance, axis=1)

# Separate dangerous asteroids (<2000 km)
danger_df = future_df[future_df["distance_to_site_km"] < 2000]

# Table + Alerts
if not danger_df.empty:
    st.error(f"🚨 WARNING: {len(danger_df)} asteroid(s) pass within 2000 km of {site_choice} between {start_date.date()} and {future_limit.date()}! Delay launches!")
    st.dataframe(danger_df[["name", "close_approach_date", "miss_distance_km",
                            "relative_velocity_kilometers_per_second", "distance_to_site_km"]])
else:
    st.success(f"🟢 Safe: No close approaches near {site_choice} between {start_date.date()} and {future_limit.date()}.")

# ----------------
# 🌐 3D Globe Visualization (Pydeck)
# ----------------
# Launch site layer
launch_data = [{"lat": lat, "lon": lon, "site": name} for name, (lat, lon) in launch_sites.items()]
launch_layer = pdk.Layer(
    "ScatterplotLayer",
    data=launch_data,
    get_position=["lon", "lat"],
    get_color=[0, 150, 255],
    get_radius=50000,
    pickable=True
)

# Asteroids layer (color based on danger)
asteroid_data = []
for _, row in future_df.iterrows():
    color = [255, 0, 0] if row["distance_to_site_km"] < 2000 else [255, 165, 0]
    asteroid_data.append({
        "lat": row["impact_lat"],
        "lon": row["impact_lon"],
        "name": row["name"],
        "date": str(row["close_approach_date"].date()),
        "dist": round(row["distance_to_site_km"], 2),
        "color": color
    })

asteroid_layer = pdk.Layer(
    "ScatterplotLayer",
    data=asteroid_data,
    get_position=["lon", "lat"],
    get_color="color",
    get_radius=80000,
    pickable=True
)

# DeckGL map
view_state = pdk.ViewState(latitude=0, longitude=0, zoom=0.8, pitch=0)

r = pdk.Deck(
    layers=[launch_layer, asteroid_layer],
    initial_view_state=view_state,
    tooltip={"text": "{name}\nDate: {date}\nDist to Site: {dist} km"}
)

st.pydeck_chart(r)
