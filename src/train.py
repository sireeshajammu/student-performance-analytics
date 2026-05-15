import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

FEATURES = [
    "total_clicks", "active_weeks", "unique_resources",
    "avg_clicks_per_day", "click_velocity", "avg_score",
    "submission_count", "avg_submission_lag"
]
TARGET = "at_risk"

def train(model_type="rf"):
    df = pd.read_csv("data/features.csv").dropna(subset=FEATURES + [TARGET])
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if model_type == "rf":
        model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
    else:
        model = LogisticRegression(max_iter=1000, class_weight="balanced")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["Not At Risk", "At Risk"]))
    print(f"AUC-ROC: {roc_auc_score(y_test, y_prob):.3f}")

    joblib.dump(model, f"models/{model_type}_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    return model

if __name__ == "__main__":
    train("rf")
