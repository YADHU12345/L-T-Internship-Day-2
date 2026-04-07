import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, classification_report, confusion_matrix

import joblib
import os

# 🔹 Step 1: Load Dataset
df = pd.read_csv(r"C:\Users\YADHU KRISHNA\Desktop\landslide_preprocessed_dataset.csv")

# 🔹 Step 2: Feature Selection
feature_cols = [
    'hour', 'day_of_week', 'day_of_year', 'is_night',
    'rainfall_intensity_mm_hr_scaled', 'soil_moisture_pct_scaled', 
    'tilt_angle_deg_scaled', 'underground_water_level_cm_scaled',
    'rainfall_rolling_2h_scaled', 'rainfall_rolling_6h_scaled',
    'soil_moisture_change_1h_scaled', 'tilt_change_1h_scaled'
]

X = df[feature_cols]
y = df['risk_label_encoded']

# 🔹 Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 🔹 Step 4: Hyperparameter Tuning (Random Forest)
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42),
    rf_params,
    cv=3,
    scoring='f1_weighted',
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_

print("✅ Best Random Forest Parameters:", rf_grid.best_params_)

# 🔹 Step 5: Extra Trees Model
et_model = ExtraTreesClassifier(
    n_estimators=200,
    class_weight='balanced',
    random_state=42
)

# 🔹 Step 6: Stacking Hybrid Model
stack_model = StackingClassifier(
    estimators=[
        ('rf', best_rf),
        ('et', et_model)
    ],
    final_estimator=LogisticRegression(max_iter=1000)
)

# 🔹 Step 7: Train Model
stack_model.fit(X_train, y_train)
print("✅ Hybrid Model Trained Successfully")

# 🔹 Step 8: Predictions
y_pred = stack_model.predict(X_test)

# 🔹 Step 9: Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
precision = precision_score(y_test, y_pred, average='weighted')

print("\n🎯 Model Performance:")
print(f"Accuracy   : {accuracy:.4f}")
print(f"F1-Score   : {f1:.4f}")
print(f"Precision  : {precision:.4f}")

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 🔹 Step 10: Save Model
os.makedirs("models", exist_ok=True)
joblib.dump(stack_model, "models/hybrid_landslide_model.pkl")

print("\n💾 Model saved at models/hybrid_landslide_model.pkl")

# 🔹 Step 11: Sample Prediction
sample = np.array([[12, 2, 150, 1, 0.8, 0.7, 0.6, 0.5, 0.9, 0.85, 0.3, 0.2]])

pred = stack_model.predict(sample)

labels = {0: "Safe", 1: "Warning", 2: "Critical"}

print("\n🔍 Sample Prediction:", labels[pred[0]])