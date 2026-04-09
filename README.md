# AI-Powered Health Analytics System

A machine learning-based healthcare analytics system that predicts cardiovascular health risks from patient clinical parameters, featuring an interactive dashboard for health risk tracking, fitness, and meal planning.

## Features

- **Heart Disease Prediction** — Predicts risk from clinical parameters with 88% accuracy
- **Multiple ML Models** — Logistic Regression, Random Forest, and Gradient Boosting
- **Interactive Dashboard** — Visual health risk indicators and trend tracking
- **Fitness Tracking** — Log and monitor physical activity
- **Meal Planning** — Personalized suggestions based on health risk profile
- **Preprocessing Pipeline** — End-to-end pipeline for data cleaning and feature engineering

## Tech Stack

| Component | Technology |
|---|---|
| ML Models | Scikit-learn (LR, RF, Gradient Boosting) |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Dashboard | (Streamlit / Power BI / specify yours) |
| Dataset | UCI Heart Disease Dataset |
| Language | Python |

## Model Performance

| Model | Accuracy |
|---|---|
| Logistic Regression | ~84% |
| Random Forest | ~87% |
| Gradient Boosting | **~88%** |

> Best model: Gradient Boosting with 88% accuracy on the UCI Heart Disease dataset.

## Dataset

Uses the [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease), which includes clinical features such as:

- Age, sex, chest pain type
- Resting blood pressure, cholesterol
- Fasting blood sugar, ECG results
- Max heart rate, exercise-induced angina
- ST depression, thalassemia type

## Getting Started

### Prerequisites

```bash
Python 3.9+
```

### Installation

```bash
git clone https://github.com/your-username/health-analytics-system.git
cd health-analytics-system
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

### Train Models

```bash
python train.py
```

## Project Structure

```
health-analytics-system/
├── app.py               # Dashboard entry point
├── train.py             # Model training script
├── predict.py           # Prediction inference
├── pipeline.py          # Data preprocessing pipeline
├── models/              # Saved trained models
├── data/                # Dataset files
├── notebooks/           # EDA and experimentation
├── requirements.txt
└── README.md
```

## How It Works

1. **Input** — Patient clinical parameters are entered via the dashboard
2. **Preprocess** — Data is cleaned, normalized, and encoded using the ML pipeline
3. **Predict** — The best-performing model outputs a risk probability score
4. **Visualize** — The dashboard displays risk level, contributing factors, and recommendations
5. **Track** — Users can log fitness and meals to monitor lifestyle improvements over time

## Future Improvements

- Integration with wearable device data (heart rate, steps)
- Real-time alert system for high-risk patients
- Support for additional disease prediction (diabetes, hypertension)
- Mobile-friendly interface

