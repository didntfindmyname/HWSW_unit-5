"""
Heart Disease Prediction - Model Training Script
Trains a Logistic Regression model on synthetic heart disease data
and saves it as model.pkl for serving via the FastAPI backend.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# ── Seed for reproducibility ──────────────────────────────────────────
np.random.seed(42)

# ── Generate synthetic heart disease dataset ──────────────────────────
N = 1000

age = np.random.randint(25, 80, N)
sex = np.random.randint(0, 2, N)                      # 0 = Female, 1 = Male
cp = np.random.randint(0, 4, N)                        # chest pain type (0-3)
trestbps = np.random.randint(90, 200, N)               # resting blood pressure
chol = np.random.randint(120, 400, N)                  # serum cholesterol mg/dl
fbs = np.random.randint(0, 2, N)                       # fasting blood sugar > 120
restecg = np.random.randint(0, 3, N)                   # resting ECG results (0-2)
thalach = np.random.randint(70, 210, N)                # max heart rate achieved
exang = np.random.randint(0, 2, N)                     # exercise-induced angina
oldpeak = np.round(np.random.uniform(0, 6.2, N), 1)   # ST depression

# Build a realistic target variable based on feature correlations
risk_score = (
    0.03 * age
    + 0.3 * sex
    + 0.4 * cp
    + 0.02 * trestbps
    + 0.005 * chol
    + 0.5 * fbs
    + 0.2 * restecg
    - 0.015 * thalach
    + 0.8 * exang
    + 0.6 * oldpeak
    + np.random.normal(0, 1, N)
)
threshold = np.median(risk_score)
target = (risk_score > threshold).astype(int)

# Assemble DataFrame
data = pd.DataFrame({
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "target": target,
})

print(f"Dataset shape: {data.shape}")
print(f"Target distribution:\n{data['target'].value_counts()}\n")

# ── Train / Test split ────────────────────────────────────────────────
X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Build pipeline (Scaler + Logistic Regression) ────────────────────
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])

pipeline.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Healthy", "At Risk"]))

# ── Save model ────────────────────────────────────────────────────────
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
joblib.dump(pipeline, model_path)
print(f"\n✅ Model saved to: {model_path}")
