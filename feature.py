# neo_feature_engineering.py

# -------------------------------
# Step 1: Import libraries
# -------------------------------
import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from datetime import datetime

# -------------------------------
# Step 2: NASA API setup
# -------------------------------
API_KEY = "kProxGD31FDYgSxOuLHEBsfVtGhMK1ydFByxhN9H"  # <-- Replace with your key
start_date = "2025-08-29"      # Adjust date as needed
end_date = "2025-09-05"

url = f"https://api.nasa.gov/neo/rest/v1/feed?start_date={start_date}&end_date={end_date}&api_key={API_KEY}"

response = requests.get(url)
data = response.json()

# -------------------------------
# Step 3: Flatten JSON into DataFrame
# -------------------------------
neo_list = []

for date in data['near_earth_objects']:
    for neo in data['near_earth_objects'][date]:
        neo_dict = {
            "name": neo['name'],
            "hazardous": neo['is_potentially_hazardous_asteroid'],
            "min_diameter_m": neo['estimated_diameter']['meters']['estimated_diameter_min'],
            "max_diameter_m": neo['estimated_diameter']['meters']['estimated_diameter_max'],
            "close_approach_date": neo['close_approach_data'][0]['close_approach_date'],
            "relative_velocity_kmh": float(neo['close_approach_data'][0]['relative_velocity']['kilometers_per_hour']),
            "miss_distance_km": float(neo['close_approach_data'][0]['miss_distance']['kilometers']),
            "orbiting_body": neo['close_approach_data'][0]['orbiting_body']
        }
        neo_list.append(neo_dict)

X_test = pd.DataFrame(neo_list)

# -------------------------------
# Step 4: Filter for Earth-approaching objects
# -------------------------------
X_test = X_test[X_test['orbiting_body'] == "Earth"].reset_index(drop=True)

# -------------------------------
# Step 5: Feature engineering
# -------------------------------

# 5a. Days to closest approach
X_test['close_approach_date'] = pd.to_datetime(X_test['close_approach_date'])
X_test['days_to_approach'] = (X_test['close_approach_date'] - datetime.now()).dt.days

# 5b. Risk score (weighted combination of distance, velocity, size, hazard)
X_test['norm_distance'] = 1 - (X_test['miss_distance_km'] / X_test['miss_distance_km'].max())
X_test['norm_velocity'] = X_test['relative_velocity_kmh'] / X_test['relative_velocity_kmh'].max()
X_test['norm_size'] = X_test['max_diameter_m'] / X_test['max_diameter_m'].max()
X_test['hazard_flag'] = X_test['hazardous'].apply(lambda x: 1 if x else 0)

X_test['risk_score'] = (0.4 * X_test['norm_distance'] +
                        0.3 * X_test['norm_velocity'] +
                        0.2 * X_test['norm_size'] +
                        0.1 * X_test['hazard_flag'])

# 5c. Categorize approach distance
def categorize_distance(dist_km):
    if dist_km < 1e7:
        return "Imminent"
    elif dist_km < 3e7:
        return "Near"
    else:
        return "Far"

X_test['approach_category'] = X_test['miss_distance_km'].apply(categorize_distance)

# -------------------------------
# Step 6: DBSCAN anomaly detection
# -------------------------------
numeric_cols = ['min_diameter_m', 'max_diameter_m', 'relative_velocity_kmh', 'miss_distance_km']
scaler_dbscan = StandardScaler()
X_dbscan = scaler_dbscan.fit_transform(X_test[numeric_cols])

model_dbscan = DBSCAN(eps=0.5, min_samples=3)  # Tune eps/min_samples for dataset
clusters = model_dbscan.fit_predict(X_dbscan)

X_test['cluster'] = clusters
anomalies_dbscan = X_test[X_test['cluster'] == -1]

# -------------------------------
# Step 7: Print results
# -------------------------------
print("\n--- All Earth-Approaching NEOs with Features ---")
print(X_test[['name', 'close_approach_date', 'miss_distance_km', 
              'relative_velocity_kmh', 'risk_score', 'approach_category', 'cluster']])

print("\n--- Detected Anomalies (DBSCAN) ---")
print(anomalies_dbscan[['name', 'close_approach_date', 'miss_distance_km', 
                        'relative_velocity_kmh', 'risk_score', 'approach_category']])
