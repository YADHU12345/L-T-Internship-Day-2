# ============================================================
# Landslide Prediction Model - Training & Testing
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
from pathlib import Path

# ------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------
DATA_PATH = "C:/hack/landslide_preprocessed/landslide_preprocessed_dataset.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully")
print(df.shape)

# ------------------------------------------------------------
# 2. Select Features & Target
# ------------------------------------------------------------
# Use scaled features (best for ML)
feature_cols = [
    "rainfall_intensity_mm_hr_scaled",
    "soil_moisture_pct_scaled",
    "tilt_angle_deg_scaled",
    "underground_water_level_cm_scaled",
    "rainfall_rolling_2h_scaled",
    "rainfall_rolling_6h_scaled",
    "soil_moisture_change_1h_scaled",
    "tilt_change_1h_scaled"
]

X = df[feature_cols]

# Target (classification)
y = df["risk_label_encoded"]

# ------------------------------------------------------------
# 3. Train-Test Split
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # important for imbalanced dataset
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# ------------------------------------------------------------
# 4. Train Model
# ------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ------------------------------------------------------------
# 5. Predictions
# ------------------------------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------------------------------
# 6. Evaluation
# ------------------------------------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# 7. Save Model
# ------------------------------------------------------------
MODEL_DIR = Path("./saved_model")
MODEL_DIR.mkdir(exist_ok=True)

model_path = MODEL_DIR / "landslide_model.pkl"

joblib.dump(model, model_path)

print(f"\nModel saved at: {model_path}")