"""
train_model.py
--------------
Trains a difficulty classifier on labeled trails from croatia_trails.csv
and saves the model to difficulty_model.pkl.

Features: distance_km, elevation_gain_m, avg_gradient_pct, duration_min
"""

import pandas as pd
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

df = pd.read_csv("../data/croatia_trails.csv")

labeled = df[df["difficulty"] != "unknown"].copy()
print(f"Labeled trails: {len(labeled)}")
print(labeled["difficulty"].value_counts().to_string())

FEATURES = ["distance_km", "elevation_gain_m", "avg_gradient_pct", "duration_min"]
X = labeled[FEATURES].values
y = labeled["difficulty"].values

le = LabelEncoder()
y_enc = le.fit_transform(y)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X, y_enc, cv=cv, scoring="accuracy")
print(f"\nCV accuracy: {np.mean(scores):.0%} +/- {np.std(scores):.0%}")
print(f"Classes: {le.classes_}")

pipeline.fit(X, y_enc)

# Feature importances
importances = pipeline.named_steps["model"].feature_importances_
for feat, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
    print(f"  {feat}: {imp:.2%}")

cv_accuracy = round(float(np.mean(scores)), 4)

with open("../data/difficulty_model.pkl", "wb") as f:
    pickle.dump({
        "model":        pipeline,
        "encoder":      le,
        "features":     FEATURES,
        "n_train":      len(labeled),
        "cv_accuracy":  cv_accuracy,
    }, f)

print("\nSaved -> difficulty_model.pkl")
