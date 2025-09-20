import requests
import pandas as pd
from datetime import datetime, timedelta

API_KEY = "kProxGD31FDYgSxOuLHEBsfVtGhMK1ydFByxhN9H"   # replace with your NASA API key
BASE_URL = "https://api.nasa.gov/neo/rest/v1/feed"

def get_neo_data(start_date, end_date):
    params = {
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "api_key": API_KEY
    }
    response = requests.get(BASE_URL, params=params)
    data = response.json()
    return data.get("near_earth_objects", {})

def classify_risk(hazardous, miss_distance_km, velocity_kms):
    if hazardous and miss_distance_km < 7500000 and velocity_kms > 5:
        return 3, "High"
    elif hazardous and miss_distance_km < 15000000:
        return 2, "Medium"
    elif hazardous:
        return 1, "Low"
    else:
        return 0, "None"

def classify_size(diameter_km):
    if diameter_km < 0.5:
        return "Small"
    elif diameter_km < 1.0:
        return "Medium"
    else:
        return "Large"

def classify_velocity(velocity_kms):
    if velocity_kms < 5:
        return "Slow"
    elif velocity_kms < 15:
        return "Moderate"
    else:
        return "Fast"

all_neo_data = []

start_year = 2020
end_year = 2025

for year in range(start_year, end_year + 1):
    print(f"Fetching data for year {year}...")
    start_date = datetime(year, 1, 1)
    while start_date.year == year:
        end_date = start_date + timedelta(days=6)
        if end_date.year != year:
            end_date = datetime(year, 12, 31)

        neos = get_neo_data(start_date, end_date)
        for date_str, neo_list in neos.items():
            for neo in neo_list:
                name = neo["name"]
                hazardous = neo["is_potentially_hazardous_asteroid"]
                est_diameter = neo["estimated_diameter"]["kilometers"]
                diameter_km = (est_diameter["estimated_diameter_min"] + est_diameter["estimated_diameter_max"]) / 2
                diameter_max_km = est_diameter["estimated_diameter_max"]

                approach = neo["close_approach_data"][0]
                close_approach_date = approach["close_approach_date"]
                miss_distance_km = float(approach["miss_distance"]["kilometers"])
                velocity_kms = float(approach["relative_velocity"]["kilometers_per_second"])

                risk_score, risk_category = classify_risk(hazardous, miss_distance_km, velocity_kms)
                size_category = classify_size(diameter_km)
                velocity_category = classify_velocity(velocity_kms)

                all_neo_data.append({
                    "name": name,
                    "date": date_str,
                    "close_approach_date": close_approach_date,
                    "diameter_km": round(diameter_km, 3),
                    "estimated_diameter_max_km": round(diameter_max_km, 3),
                    "miss_distance_km": round(miss_distance_km, 2),
                    "relative_velocity_kilometers_per_second": round(velocity_kms, 2),
                    "hazardous": hazardous,
                    "is_potentially_hazardous_asteroid": hazardous,
                    "risk_score": risk_score,
                    "risk_category": risk_category,
                    "size_category": size_category,
                    "velocity_category": velocity_category
                })

        start_date = end_date + timedelta(days=1)

# Save to CSV
df = pd.DataFrame(all_neo_data)
df.to_csv("neo_2020_2025.csv", index=False)

print(f"✅ Data collection complete. {len(df)} rows saved to neo_2020_2025.csv")
