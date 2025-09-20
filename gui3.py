import streamlit as st
import pandas as pd
from datetime import datetime

# Load your dataset
df = pd.read_csv(r"E:\c drive\Aerospace\neo_2020_2025.csv")

# Convert date columns properly
df["close_approach_date"] = pd.to_datetime(df["close_approach_date"], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce")

st.title("🌍🚀 Near-Earth Object (NEO) Tracker")

# ---- Closest Approach Times ----
st.subheader("📅 Closest Approach Times")
today = pd.Timestamp(datetime.today().date())

future_df = df[df["close_approach_date"] >= today].copy()
future_df = future_df.sort_values("close_approach_date")

if not future_df.empty:
    soonest = future_df.iloc[0]
    st.markdown(
        f"🚨 The next closest approach is on **{soonest['close_approach_date']}** "
        f"by **{soonest['name']}** at distance **{soonest['miss_distance_km']:,} km** 🚨"
    )

    st.write("### 10 Soonest Approaches")
    st.dataframe(
        future_df[[
            "name", "close_approach_date", "miss_distance_km",
            "relative_velocity_kilometers_per_second",
            "estimated_diameter_max_km", "risk_category"
        ]].head(10)
    )
else:
    st.write("✅ No future approaches found in dataset.")

# ---- NASA Planetary Defense Action Center ----
st.subheader("🛡️ NASA Planetary Defense Action Center")

risk_choice = st.selectbox("Select Risk Category:", df["risk_category"].unique())
size_choice = st.selectbox("Select Size Category:", df["size_category"].unique())
velocity_choice = st.selectbox("Select Velocity Category:", df["velocity_category"].unique())

filtered = df[
    (df["risk_category"] == risk_choice) &
    (df["size_category"] == size_choice) &
    (df["velocity_category"] == velocity_choice)
]

st.write(f"✅ Found {len(filtered)} NEO(s) matching your criteria")

if not filtered.empty:
    st.dataframe(
        filtered[[
            "name", "close_approach_date", "miss_distance_km",
            "relative_velocity_kilometers_per_second",
            "estimated_diameter_max_km", "risk_category",
            "size_category", "velocity_category"
        ]]
    )

    # ---- Action Strategy Logic ----
    def get_action_strategy(risk, size, velocity):
        if risk == "Low":
            if size == "Small" and velocity == "Slow":
                return {
                    "action": "Track only",
                    "details": "Use ground-based telescopes (e.g., Pan-STARRS, Catalina Sky Survey) for monitoring.",
                    "color": "🟢"
                }
            elif size == "Large" or velocity == "Fast":
                return {
                    "action": "Enhanced Tracking",
                    "details": "Employ space-based telescopes (e.g., NEOWISE) and radar (e.g., Goldstone Radar).",
                    "color": "🟡"
                }

        elif risk == "Medium":
            if size == "Small":
                return {
                    "action": "Issue Alerts",
                    "details": "Notify International Asteroid Warning Network (IAWN) & Minor Planet Center (MPC).",
                    "color": "🟠"
                }
            else:
                return {
                    "action": "Prepare Mitigation",
                    "details": "Coordinate with NASA Planetary Defense Coordination Office (PDCO) & ESA’s SSA program.",
                    "color": "🟠"
                }

        elif risk == "High":
            if size == "Small" and velocity == "Fast":
                return {
                    "action": "Issue Global Alerts",
                    "details": "Alert United Nations Committee on Peaceful Uses of Outer Space (COPUOS) & IAWN.",
                    "color": "🔴"
                }
            elif size == "Large":
                return {
                    "action": "Mission-Level Response",
                    "details": "Launch mission concepts like NASA’s DART/Kinetic Impactor, nuclear standoff, or gravity tractor.",
                    "color": "🚨"
                }

        return {
            "action": "Track only",
            "details": "Standard monitoring with ground-based observatories.",
            "color": "⚪"
        }

    # Apply strategy to current filter
    strategy = get_action_strategy(risk_choice, size_choice, velocity_choice)
    st.markdown(
        f"{strategy['color']} **Recommended Action:** {strategy['action']}  \n"
        f"📋 **Details:** {strategy['details']}"
    )

# ---- Time Travel (Future Exploration) ----
st.subheader("⏳ Explore NEO Approaches Over Time")

start_date = st.date_input("Select start date:", today)
end_date = st.date_input("Select end date:", datetime(2025, 12, 31))

mask = (df["close_approach_date"] >= pd.to_datetime(start_date)) & \
       (df["close_approach_date"] <= pd.to_datetime(end_date))

time_filtered = df[mask]

st.write(f"NEOs approaching between {start_date} and {end_date}: **{len(time_filtered)}**")

if not time_filtered.empty:
    st.dataframe(
        time_filtered[[
            "name", "close_approach_date", "miss_distance_km",
            "relative_velocity_kilometers_per_second",
            "estimated_diameter_max_km", "risk_category"
        ]].head(20)
    )
