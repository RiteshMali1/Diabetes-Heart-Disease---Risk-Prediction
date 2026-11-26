import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

output_dir = "trained_model"
os.makedirs(output_dir, exist_ok=True)

print("=" * 60)
print("  DIABETES & HEART DISEASE RISK PREDICTION TRAINING")
print("  Feedforward DNN with Dropout & L2 Regularization")
print("=" * 60)

# ==============================================================================
# PART 1: DIABETES RISK PREDICTION MODEL
# ==============================================================================
print("\n" + "=" * 40)
print("  1. TRAINING DIABETES MODEL")
print("=" * 40)

diabetes_path = os.path.join("Data", "diabetes.csv")
if not os.path.exists(diabetes_path):
    diabetes_path = os.path.join("data", "diabetes.csv")

if not os.path.exists(diabetes_path):
    raise FileNotFoundError("diabetes.csv not found in Data folder!")

data_diabetes = pd.read_csv(diabetes_path)
print(f"[Diabetes] Dataset Loaded: {data_diabetes.shape[0]} rows, {data_diabetes.shape[1]} columns")

X_diab = data_diabetes.drop("Outcome", axis=1)
y_diab = data_diabetes["Outcome"]

# Impute biologically invalid zero values with median
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    if col in X_diab.columns:
        X_diab[col] = X_diab[col].replace(0, np.nan)
        X_diab[col] = X_diab[col].fillna(X_diab[col].median())

X_diab_train, X_diab_test, y_diab_train, y_diab_test = train_test_split(
    X_diab, y_diab, test_size=0.20, random_state=42, stratify=y_diab
)

scaler_diab = StandardScaler()
X_diab_train_scaled = scaler_diab.fit_transform(X_diab_train)
X_diab_test_scaled = scaler_diab.transform(X_diab_test)

print(f"[Diabetes] Train samples: {len(X_diab_train)} | Test samples: {len(X_diab_test)}")

model_diab = Sequential([
    Input(shape=(X_diab_train_scaled.shape[1],)),
    Dense(32, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.30),
    Dense(16, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.20),
    Dense(1, activation="sigmoid")
])

model_diab.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop_diab = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

model_diab.fit(
    X_diab_train_scaled,
    y_diab_train,
    validation_split=0.20,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop_diab],
    verbose=0
)

diab_probs = model_diab.predict(X_diab_test_scaled, verbose=0).ravel()
diab_preds = (diab_probs >= 0.5).astype(int)
acc_diab = accuracy_score(y_diab_test, diab_preds)

print(f">> [Diabetes] Test Accuracy: {acc_diab * 100:.2f}% <<")
print("Confusion Matrix:")
print(confusion_matrix(y_diab_test, diab_preds))

# Save Diabetes artifacts
model_diab.save(os.path.join(output_dir, "diabetes_model.keras"))
joblib.dump(scaler_diab, os.path.join(output_dir, "diabetes_scaler.pkl"))
joblib.dump(scaler_diab, os.path.join(output_dir, "scaler.pkl"))
joblib.dump(X_diab.columns.tolist(), os.path.join(output_dir, "diabetes_features.pkl"))
joblib.dump(X_diab.columns.tolist(), os.path.join(output_dir, "features.pkl"))
print("[Diabetes] Artifacts saved successfully.")

# ==============================================================================
# PART 2: HEART DISEASE RISK PREDICTION MODEL
# ==============================================================================
print("\n" + "=" * 40)
print("  2. TRAINING HEART DISEASE MODEL")
print("=" * 40)

heart_path = os.path.join("Data", "heart.csv")
if not os.path.exists(heart_path):
    heart_path = os.path.join("data", "heart.csv")

if not os.path.exists(heart_path):
    raise FileNotFoundError("heart.csv not found in Data folder!")

data_heart = pd.read_csv(heart_path)
print(f"[Heart Disease] Dataset Loaded: {data_heart.shape[0]} rows, {data_heart.shape[1]} columns")

target_col = "target" if "target" in data_heart.columns else data_heart.columns[-1]
X_heart = data_heart.drop(target_col, axis=1)
y_heart = data_heart[target_col]

X_heart_train, X_heart_test, y_heart_train, y_heart_test = train_test_split(
    X_heart, y_heart, test_size=0.20, random_state=42, stratify=y_heart
)

scaler_heart = StandardScaler()
X_heart_train_scaled = scaler_heart.fit_transform(X_heart_train)
X_heart_test_scaled = scaler_heart.transform(X_heart_test)

print(f"[Heart Disease] Train samples: {len(X_heart_train)} | Test samples: {len(X_heart_test)}")

model_heart = Sequential([
    Input(shape=(X_heart_train_scaled.shape[1],)),
    Dense(32, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.30),
    Dense(16, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.20),
    Dense(1, activation="sigmoid")
])

model_heart.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop_heart = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

model_heart.fit(
    X_heart_train_scaled,
    y_heart_train,
    validation_split=0.20,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop_heart],
    verbose=0
)

heart_probs = model_heart.predict(X_heart_test_scaled, verbose=0).ravel()
heart_preds = (heart_probs >= 0.5).astype(int)
acc_heart = accuracy_score(y_heart_test, heart_preds)

print(f">> [Heart Disease] Test Accuracy: {acc_heart * 100:.2f}% <<")
print("Confusion Matrix:")
print(confusion_matrix(y_heart_test, heart_preds))
print("\nClassification Report:")
print(classification_report(y_heart_test, heart_preds))

# Save Heart Disease artifacts
model_heart.save(os.path.join(output_dir, "heart_model.keras"))
joblib.dump(scaler_heart, os.path.join(output_dir, "heart_scaler.pkl"))
joblib.dump(X_heart.columns.tolist(), os.path.join(output_dir, "heart_features.pkl"))
print("[Heart Disease] Artifacts saved successfully.")

print("\n" + "=" * 60)
print("TRAINING COMPLETE FOR BOTH DIABETES & HEART DISEASE!")
print(f" - Diabetes Model Accuracy:     {acc_diab * 100:.2f}%")
print(f" - Heart Disease Model Accuracy: {acc_heart * 100:.2f}%")
print("=" * 60)