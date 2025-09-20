import pandas as pd
import numpy as np
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from imblearn.over_sampling import RandomOverSampler
import joblib

# --- Fetch data if CSV doesn't exist ---
try:
    df = pd.read_csv("neo_features_final.csv")
    print("Loading feature-engineered data...")
except FileNotFoundError:
    print("neo_features_final.csv not found, fetching data from NASA API...")
    api_key = "kProxGD31FDYgSxOuLHEBsfVtGhMK1ydFByxhN9H"
    url = f"https://api.nasa.gov/neo/rest/v1/neo/browse?api_key={api_key}"
    response = requests.get(url)
    data = response.json()
    records = []
    for neo in data['near_earth_objects']:
        for cad in neo['close_approach_data']:
            if cad['orbiting_body'] != 'Earth':
                continue
            records.append({
                'name': neo['name'],
                'close_approach_date': cad['close_approach_date'],
                'miss_distance_km': float(cad['miss_distance']['kilometers']),
                'relative_velocity_kmh': float(cad['relative_velocity']['kilometers_per_hour']),
                'estimated_diameter_min': neo['estimated_diameter']['meters']['estimated_diameter_min'],
                'estimated_diameter_max': neo['estimated_diameter']['meters']['estimated_diameter_max'],
                'is_potentially_hazardous_asteroid': int(neo['is_potentially_hazardous_asteroid'])
            })
    df = pd.DataFrame(records)
    df.to_csv("neo_features_final.csv", index=False)
    print("CSV saved as neo_features_final.csv.")

# --- Ensure the hazardous column exists ---
if 'is_potentially_hazardous_asteroid' not in df.columns:
    df['is_potentially_hazardous_asteroid'] = 0

# --- Feature engineering ---
df['risk_score'] = (
    (1 / (df['miss_distance_km'] + 1e-6)) * 0.4 +
    (df['relative_velocity_kmh'] / df['relative_velocity_kmh'].max()) * 0.1 +
    ((df['estimated_diameter_min'] + df['estimated_diameter_max'])/2 / df['estimated_diameter_max'].max()) * 0.5 +
    df['is_potentially_hazardous_asteroid']*0.5
)

def categorize_approach(dist):
    if dist < 1e6:
        return 'Imminent'
    elif dist < 3e7:
        return 'Near'
    else:
        return 'Far'

df['approach_category'] = df['miss_distance_km'].apply(categorize_approach)

# --- Map risk_score to label ---
def risk_label(score):
    if score > 0.6:
        return 'High'
    elif score > 0.3:
        return 'Medium'
    else:
        return 'Low'

df['risk_label'] = df['risk_score'].apply(risk_label)

# --- Balance dataset using oversampling ---
print("Class distribution before balancing:\n", df['risk_label'].value_counts())
ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(df[['risk_score']], df['risk_label'])
df_balanced = pd.DataFrame(X_res, columns=['risk_score'])
df_balanced['risk_label'] = y_res
print("Class distribution after oversampling:\n", df_balanced['risk_label'].value_counts())

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    df_balanced[['risk_score']], df_balanced['risk_label'],
    test_size=0.2, random_state=42, stratify=df_balanced['risk_label']
)
print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# --- Train Random Forest ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print("Model training completed.")

# --- Evaluate ---
y_pred = rf.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, average='weighted'), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# --- Save model & balanced CSV ---
joblib.dump(rf, "rf_asteroid_model_fast.pkl")
df_balanced.to_csv("neo_features_balanced.csv", index=False)
print("Saved rf_asteroid_model_fast.pkl and neo_features_balanced.csv")
