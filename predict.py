"""
predict.py — Prediction logic for Health Risk Predictor.
"""

import os
import joblib
import numpy as np


def predict_risk(age, sex, cp, trestbps, chol, fbs,
                 restecg, thalach, exang, oldpeak, slope, ca, thal):
    """Predict heart disease risk for a single patient.

    Parameters
    ----------
    age      : int   — patient age
    sex      : int   — 1=Male, 0=Female
    cp       : int   — chest pain type (0-3)
    trestbps : float — resting blood pressure
    chol     : float — cholesterol level
    fbs      : int   — fasting blood sugar (0/1)
    restecg  : int   — resting ECG (0-2)
    thalach  : float — max heart rate
    exang    : int   — exercise induced angina (0/1)
    oldpeak  : float — ST depression
    slope    : int   — slope of ST segment (0-2)
    ca       : int   — number of major vessels (0-4)
    thal     : int   — thalassemia (1-3)

    Returns
    -------
    dict with keys: risk_score, risk_level, prediction, confidence
    """

    # ── Load persisted model and scaler ──
    model_path = os.path.join("models", "heart_model.pkl")
    scaler_path = os.path.join("models", "scaler.pkl")

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Model files not found. Please run: python model.py"
        )

    # ── Input validation warnings (non-blocking) ──
    warnings = []
    if not (20 <= age <= 100):
        warnings.append("Age seems unusual. Expected 20–100.")
    if not (100 <= chol <= 400):
        warnings.append("Cholesterol seems unusual. Expected 100–400.")
    if not (80 <= trestbps <= 200):
        warnings.append("Blood pressure seems unusual. Expected 80–200.")
    if not (60 <= thalach <= 220):
        warnings.append("Max heart rate seems unusual. Expected 60–220.")
    for w in warnings:
        print(f"Warning: {w}")

    # ── Build input array in exact training column order ──
    input_data = np.array([[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak, slope, ca, thal
    ]])

    # ── Scale using fitted scaler ──
    input_scaled = scaler.transform(input_data)

    # ── Predict class and probability ──
    prediction = int(model.predict(input_scaled)[0])
    proba = model.predict_proba(input_scaled)[0]
    risk_score = round(float(proba[1]), 4)
    confidence = f"{round(max(proba) * 100, 1)}%"

    # ── Map score to risk level ──
    if risk_score < 0.40:
        risk_level = "Low Risk"
    elif risk_score <= 0.70:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "prediction": prediction,
        "confidence": confidence,
    }
