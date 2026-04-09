"""
preprocess.py — Data preprocessing for Health Risk Predictor.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    """Load CSV dataset from filepath. Returns pandas DataFrame."""
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. Run python model.py first."
        )
    except Exception as e:
        raise Exception(f"Error loading data: {e}")


def clean_data(df):
    """Remove nulls, duplicates, fix dtypes. Returns cleaned DataFrame."""
    print(f"Before cleaning: {df.shape}")
    df = df.dropna()
    df = df.drop_duplicates()
    # Cast integer columns
    int_cols = ["age", "sex", "cp", "fbs", "restecg",
                "exang", "slope", "ca", "thal", "target"]
    # Cast float columns
    float_cols = ["trestbps", "chol", "thalach", "oldpeak"]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
    df = df.reset_index(drop=True)
    print(f"After cleaning: {df.shape}")
    return df


def encode_features(df):
    """Encode categorical features if needed. Returns DataFrame.

    Dataset is already numeric — no encoding needed.
    Kept for pipeline completeness and future extension.
    """
    return df


def split_data(df):
    """Split into features and target.

    Returns X_train, X_test, y_train, y_test.
    Uses stratify=y for balanced split.
    """
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """Scale features using StandardScaler.

    Fits only on training data to prevent data leakage.
    Saves fitted scaler to models/scaler.pkl.
    Returns scaled X_train and X_test as numpy arrays.
    """
    scaler = StandardScaler()
    # Fit on train only, transform both
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # Persist scaler for inference
    scaler_path = os.path.join("models", "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    return X_train_scaled, X_test_scaled
