# gui.py
import os
import hashlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import joblib

# ----------------------
# Config
DATA_CANDIDATES = [ r"E:\c drive\Aerospace\neo_2020_2025.csv"]
MODEL_PATH = "rf_asteroid_model_fast_joblib.pkl"  # optional (not used for plotting)

# ----------------------
# Load data
data_path = None
for p in DATA_CANDIDATES:
    if os.path.exists(p):
        data_path = p
        break

if not data_path:
    st.error("CSV not found. Place neo_2020_2025.csv (or neo_features_balanced2.csv) next to gui.py.")
    st.stop()

df = pd.read_csv(data_path)

# Required columns (new schema)
required = [
    "name", "close_approach_date",
    "diameter_km", "estimated_diameter_max_km",
    "miss_distance_km", "relative_velocity_kilometers_per_second",
    "is_potentially_hazardous_asteroid",
    "risk_category", "size_category", "velocity_category"
]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"CSV is missing columns: {missing}")
    st.stop()

# Clean numeric columns
df["diameter_km"] = pd.to_numeric(df["diameter_km"], errors="coerce")
df["estimated_diameter_max_km"] = pd.to_numeric(df["estimated_diameter_max_km"], errors="coerce")
df["relative_velocity_kilometers_per_second"] = pd.to_numeric(df["relative_velocity_kilometers_per_second"], errors="coerce")
df["miss_distance_km"] = pd.to_numeric(df["miss_distance_km"], errors="coerce")
df = df.dropna(subset=["diameter_km", "relative_velocity_kilometers_per_second", "miss_distance_km"])

# ----------------------
# Optional: load model (not strictly needed for viz)
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        model = None

# ----------------------
# UI
# Sidebar Filters
st.sidebar.header("Filters")
risk_options = sorted(df["risk_category"].dropna().unique().tolist())
selected_risks = st.sidebar.multiselect(
    "Risk Level",
    options=risk_options,
    default=risk_options
)

# Checkbox to ignore numeric filters
show_all = st.sidebar.checkbox("Show all asteroids (ignore numeric filters)", value=True)

# Numeric sliders using percentiles
def slider_range(series, pad=0.05):
    s = series.dropna()
    if s.empty:
        return (0.0, 1.0)
    mn, mx = float(s.min()), float(s.max())
    if mn == mx:
        return (mn, mx if mx > 0 else mn + 1.0)
    span = mx - mn
    return (max(0.0, mn - pad*span), mx + pad*span)


size_min, size_max = slider_range(df["diameter_km"])
vel_min, vel_max = slider_range(df["relative_velocity_kilometers_per_second"])
dist_min, dist_max = slider_range(df["miss_distance_km"])

size_sel = st.sidebar.slider("Size (m)", float(size_min), float(size_max), (float(size_min), float(size_max)))
vel_sel = st.sidebar.slider("Velocity (km/s)", float(vel_min), float(vel_max), (float(vel_min), float(vel_max)))
dist_sel = st.sidebar.slider("Miss Distance (km)", float(dist_min), float(dist_max), (float(dist_min), float(dist_max)))

# Apply filters
if show_all:
    filtered_df = df[df["risk_category"].isin(selected_risks)].copy()
else:
    mask = (
        (df["risk_category"].isin(selected_risks)) &
        (df["diameter_km"].between(size_sel[0], size_sel[1])) &
        (df["relative_velocity_kilometers_per_second"].between(vel_sel[0], vel_sel[1])) &
        (df["miss_distance_km"].between(dist_sel[0], dist_sel[1]))
    )
    filtered_df = df.loc[mask].copy()


st.sidebar.subheader("Summary")
st.sidebar.write(f"Asteroids shown: **{len(filtered_df)}**")
for r in risk_options:
    st.sidebar.write(f"{r}: {int((filtered_df['risk_category'] == r).sum())}")

# ----------------------
# 3D positions
md = filtered_df["miss_distance_km"].clip(lower=1.0)
minlog = float(np.log10(md.min())) if not md.empty else 0.0
maxlog = float(np.log10(md.max())) if not md.empty else 1.0
if maxlog == minlog:
    maxlog += 1.0

def row_to_xyz(name: str, miss_km: float):
    seed = int(hashlib.md5(str(name).encode()).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2*np.pi)
    phi = rng.uniform(0, np.pi)

    t = (np.log10(max(miss_km, 1.0)) - minlog) / (maxlog - minlog)
    radius = 1.2 + 2.2 * float(np.clip(t, 0.0, 1.0))

    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return x, y, z

coords = np.array([row_to_xyz(n, d) for n, d in zip(filtered_df["name"], filtered_df["miss_distance_km"])])
if len(coords):
    x, y, z = coords[:,0], coords[:,1], coords[:,2]
else:
    x = y = z = np.array([])

# Marker size from diameter (bounded)
s_median = float(df["diameter_km"].median()) if not df["diameter_km"].empty else 1.0
marker_size = np.clip((filtered_df["diameter_km"] / max(s_median, 1e-6)) * 8.0, 3.0, 18.0)

# Colors by risk
color_map = {"High": "red", "Medium": "orange", "Low": "lime"}
colors = [color_map.get(r, "lightgray") for r in filtered_df["risk_category"]]

# Hover text
hover_text = [
    f"<b>{n}</b><br>"
    f"Risk: {r}<br>"
    f"Diameter: {s:.2f} km<br>"
    f"Velocity: {v:.2f} km/s<br>"
    f"Miss Dist: {d:,.0f} km<br>"
    f"Hazardous: {'Yes' if h else 'No'}"
    for n, r, s, v, d, h in zip(
        filtered_df["name"],
        filtered_df["risk_category"],
        filtered_df["diameter_km"],
        filtered_df["relative_velocity_kilometers_per_second"],
        filtered_df["miss_distance_km"],
        filtered_df["is_potentially_hazardous_asteroid"]
    )
]

# ----------------------
# Build figure
fig = go.Figure()

# Earth
u = np.linspace(0, 2*np.pi, 60)
v = np.linspace(0, np.pi, 60)
earth_x = np.outer(np.cos(u), np.sin(v))
earth_y = np.outer(np.sin(u), np.sin(v))
earth_z = np.outer(np.ones_like(u), np.cos(v))
fig.add_trace(go.Surface(
    x=earth_x, y=earth_y, z=earth_z,
    colorscale=[[0, "rgb(30,90,200)"], [1, "rgb(30,90,200)"]],
    showscale=False,
    opacity=1.0,
    name="Earth"
))

# Asteroids
fig.add_trace(go.Scatter3d(
    x=x, y=y, z=z,
    mode='markers',
    marker=dict(size=marker_size, color=colors, opacity=0.9),
    text=hover_text,
    hoverinfo='text',
    name="Asteroids"
))

# Layout
fig.update_layout(
    scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False),
        aspectmode="data",
        bgcolor="black"
    ),
    margin=dict(l=0, r=0, t=0, b=0),
    paper_bgcolor="black",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=0.02,
        xanchor="center",
        x=0.5,
        font=dict(color="white")
    ),
)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})

# ----------------------
# Data table
st.subheader("Asteroid Data")
show_cols = [
    "name", "close_approach_date", "risk_category",
    "diameter_km", "estimated_diameter_max_km",
    "relative_velocity_kilometers_per_second", "miss_distance_km",
    "is_potentially_hazardous_asteroid"
]
available_cols = [c for c in show_cols if c in filtered_df.columns]
st.dataframe(filtered_df[available_cols].reset_index(drop=True), use_container_width=True)

st.caption("Tip: Rotate, pan, and zoom the 3D scene. Colors: High=Red, Medium=Orange, Low=Lime.")
