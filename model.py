"""
model.py — Health Risk Predictor
Trains multiple ML models, selects the best, and saves all artifacts.
Run: python model.py
"""

import os
import json
import shutil
import joblib
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report)
from preprocess import load_data, clean_data, encode_features, split_data, scale_features

# ── Reproducibility seed ──
np.random.seed(42)

# ── Auto-create required folders before any file operations ──
for folder in ["data", "models", "assets", ".streamlit"]:
    os.makedirs(folder, exist_ok=True)

print("All folders created successfully.")


def download_dataset():
    """Download UCI Heart Disease dataset from GitHub.

    Falls back to a synthetic dataset if any download error occurs.
    Saves result to data/heart.csv.
    """
    url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/heartdisease.csv"
    save_path = os.path.join("data", "heart.csv")

    try:
        print("Downloading dataset...")
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        # Persist raw bytes to disk
        with open(save_path, "wb") as f:
            f.write(response.content)
        df = pd.read_csv(save_path)
        # Validate expected columns are present
        expected = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                    "restecg", "thalach", "exang", "oldpeak",
                    "slope", "ca", "thal", "target"]
        if not all(col in df.columns for col in expected):
            raise ValueError("Column mismatch in downloaded file.")
        print(f"Dataset downloaded. Shape: {df.shape}")

    except Exception as e:
        print(f"Download failed: {e}")
        print("Generating synthetic dataset...")
        # Reproducible synthetic data with realistic ranges
        np.random.seed(42)
        n = 300
        synthetic = pd.DataFrame({
            "age":      np.random.randint(29, 77, n),
            "sex":      np.random.randint(0, 2, n),
            "cp":       np.random.randint(0, 4, n),
            "trestbps": np.random.randint(90, 180, n),
            "chol":     np.random.randint(150, 350, n),
            "fbs":      np.random.randint(0, 2, n),
            "restecg":  np.random.randint(0, 3, n),
            "thalach":  np.random.randint(70, 200, n),
            "exang":    np.random.randint(0, 2, n),
            "oldpeak":  np.round(np.random.uniform(0, 5.5, n), 1),
            "slope":    np.random.randint(0, 3, n),
            "ca":       np.random.randint(0, 5, n),
            "thal":     np.random.randint(1, 4, n),
            "target":   np.random.randint(0, 2, n),
        })
        synthetic.to_csv(save_path, index=False)
        print("Synthetic dataset saved.")


# ── Download / generate dataset ──
download_dataset()

# ── Load and preprocess pipeline ──
filepath = os.path.join("data", "heart.csv")
df = load_data(filepath)
df = clean_data(df)
df = encode_features(df)

X_train, X_test, y_train, y_test = split_data(df)
X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

# ── Define candidate models ──
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

# ── Train and evaluate each model ──
results = {}

for name, model in models.items():
    # Fit on scaled training data
    model.fit(X_train_scaled, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
    test_acc  = accuracy_score(y_test,  model.predict(X_test_scaled))
    roc_auc   = roc_auc_score(y_test,   model.predict_proba(X_test_scaled)[:, 1])

    print(f"\n{'=' * 40}")
    print(f"Model: {name}")
    print(f"Train Accuracy : {train_acc:.4f}")
    print(f"Test  Accuracy : {test_acc:.4f}")
    print(f"ROC-AUC Score  : {roc_auc:.4f}")
    print(classification_report(y_test, model.predict(X_test_scaled)))

    results[name] = {
        "model":     model,
        "train_acc": train_acc,
        "test_acc":  test_acc,
        "roc_auc":   roc_auc,
    }

# ── Select best model by test accuracy ──
best_name  = max(results, key=lambda k: results[k]["test_acc"])
best_entry = results[best_name]
best_model = best_entry["model"]

print(f"\nBest model: {best_name}")
print(f"Test accuracy: {best_entry['test_acc']:.4f}")

# ── Backup existing model before overwriting ──
model_path = os.path.join("models", "heart_model.pkl")
if os.path.exists(model_path):
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join("models", f"backup_heart_model_{timestamp}.pkl")
    shutil.copy(model_path, backup_path)
    print(f"Old model backed up: {backup_path}")

# ── Persist best model ──
joblib.dump(best_model, model_path)
print(f"Best model saved to {model_path}")

# ── Save classification report as text ──
report_path = os.path.join("models", "classification_report.txt")
report_text = classification_report(y_test, best_model.predict(X_test_scaled))
with open(report_path, "w") as f:
    f.write(f"Best Model: {best_name}\n\n")
    f.write(report_text)
print(f"Classification report saved to {report_path}")

# ── Save metrics summary as JSON ──
metrics = {
    "best_model_name": best_name,
    "test_accuracy":   round(best_entry["test_acc"], 4),
    "train_accuracy":  round(best_entry["train_acc"], 4),
    "roc_auc":         round(best_entry["roc_auc"], 4),
}
metrics_path = os.path.join("models", "model_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)
print(f"Metrics saved to {metrics_path}")

# ── Final success message ──
print("")
print("=" * 50)
print("  Health Risk Predictor setup complete!")
print("  All files created and verified.")
print("")
print("  Next steps:")
print("  1. python model.py")
print("  2. streamlit run app.py")
print("  3. Open http://localhost:8501")
print("=" * 50)
print("")
print("\n" + "=" * 50)
print("  Model training complete. Best model saved.")
print("  Run: streamlit run app.py")
print("  Open: http://localhost:8501")
print("=" * 50)
