"""
app.py — Health Risk Predictor Dashboard
Run: streamlit run app.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from predict import predict_risk

# ────────────────────────────────────────────
# CRASH GUARD — Must be first Streamlit call
# ────────────────────────────────────────────
model_path = os.path.join("models", "heart_model.pkl")
if not os.path.exists(model_path):
    st.error("Model file not found. Please run: python model.py first.")
    st.code("python model.py", language="bash")
    st.stop()

# ── Page config ──
st.set_page_config(
    page_title="Health Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def load_css():
    """Load custom CSS from assets/style.css."""
    css_path = os.path.join("assets", "style.css")
    try:
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass  # CSS is optional — app works without it


load_css()


@st.cache_data
def load_dataset():
    """Load heart disease dataset from disk. Cached for performance."""
    path = os.path.join("data", "heart.csv")
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        st.error("Dataset not found. Please run: python model.py first.")
        st.stop()


@st.cache_resource
def load_model_and_scaler():
    """Load trained model and scaler. Cached for performance."""
    try:
        model  = joblib.load(os.path.join("models", "heart_model.pkl"))
        scaler = joblib.load(os.path.join("models", "scaler.pkl"))
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()


def run_app():
    """Main application function — wrapped in global error handler."""

    df = load_dataset()
    model, scaler = load_model_and_scaler()

    # ── Sidebar navigation ──
    st.sidebar.title("❤️ Health Risk Predictor")
    st.sidebar.markdown("---")
    page = st.sidebar.radio("Navigate", [
        "🏠 Home",
        "📊 EDA Dashboard",
        "🔍 Risk Predictor",
        "🏃 Fitness Tracker",
        "🥗 Meal Planner",
        "📈 Model Performance"
    ])
    st.sidebar.markdown("---")
    st.sidebar.caption("Built with Python · Scikit-learn · Streamlit")

    # ════════════════════════════════════════
    # PAGE 1 — HOME
    # ════════════════════════════════════════
    if page == "🏠 Home":

        st.title("❤️ Health Risk Predictor")
        st.subheader("AI-powered Heart Disease Risk Analysis")
        st.markdown("---")

        # 4 summary metric cards
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records",   len(df))
        col2.metric("Average Age",     f"{df['age'].mean():.1f} yrs")
        col3.metric("Avg Cholesterol", f"{df['chol'].mean():.1f} mg/dL")
        col4.metric("At-Risk Patients",
                    f"{round(df['target'].mean() * 100, 1)}%")

        st.markdown("---")
        st.markdown("""
        ### About This Project
        This application uses Machine Learning to predict the risk of
        heart disease based on clinical parameters.

        **What you can do:**
        - Explore the dataset visually on the EDA Dashboard
        - Enter patient details to predict heart disease risk
        - View model accuracy and performance metrics

        **Dataset:** UCI Heart Disease Dataset — 303 patient records,
        14 clinical features.
        """)

        st.info(
            "Navigate using the sidebar to explore EDA, "
            "predict risk, or view model performance."
        )

    # ════════════════════════════════════════
    # PAGE 2 — EDA DASHBOARD
    # ════════════════════════════════════════
    elif page == "📊 EDA Dashboard":

        st.title("📊 Exploratory Data Analysis")
        st.markdown("---")

        # Age group binning for bar chart
        bins   = [29, 39, 49, 59, 69, 79]
        labels = ["29-39", "40-49", "50-59", "60-69", "70+"]
        df["age_group"] = pd.cut(
            df["age"], bins=bins, labels=labels, right=True
        )
        age_chol = df.groupby("age_group", observed=True)["chol"].mean().reset_index()

        col1, col2 = st.columns(2)

        # Chart 1 — Average Cholesterol by Age Group (bar)
        with col1:
            fig1 = px.bar(
                age_chol,
                x="age_group", y="chol",
                title="Average Cholesterol by Age Group",
                labels={"age_group": "Age Group", "chol": "Avg Cholesterol (mg/dL)"},
                color="chol",
                color_continuous_scale="Blues",
            )
            fig1.update_layout(showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)

        # Chart 2 — Disease vs No Disease (donut)
        with col2:
            disease_counts = df["target"].value_counts().reset_index()
            disease_counts.columns = ["target", "count"]
            disease_counts["label"] = disease_counts["target"].map(
                {0: "No Disease", 1: "Heart Disease"}
            )
            fig2 = px.pie(
                disease_counts,
                values="count", names="label",
                title="Disease vs No Disease",
                hole=0.45,
                color_discrete_sequence=["#1D9E75", "#E24B4A"],
            )
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)

        # Chart 3 — Age vs Max Heart Rate (scatter with trendline)
        with col3:
            fig3 = px.scatter(
                df,
                x="age", y="thalach",
                color=df["target"].map({0: "No Disease", 1: "Heart Disease"}),
                trendline="ols",
                title="Age vs Max Heart Rate",
                labels={
                    "age": "Age",
                    "thalach": "Max Heart Rate (bpm)",
                    "color": "Status"
                },
                color_discrete_sequence=["#1D9E75", "#E24B4A"],
            )
            st.plotly_chart(fig3, use_container_width=True)

        # Chart 4 — Cholesterol Distribution by Disease Status (box)
        with col4:
            df_box = df.copy()
            df_box["Disease Status"] = df_box["target"].map(
                {0: "No Disease", 1: "Heart Disease"}
            )
            fig4 = px.box(
                df_box,
                x="Disease Status", y="chol",
                title="Cholesterol Distribution by Disease Status",
                labels={"chol": "Cholesterol (mg/dL)"},
                color="Disease Status",
                color_discrete_sequence=["#1D9E75", "#E24B4A"],
            )
            st.plotly_chart(fig4, use_container_width=True)

        # Chart 5 — Full-width correlation heatmap
        numeric_df = df.select_dtypes(include=[np.number]).drop(
            columns=["age_group"], errors="ignore"
        )
        corr = numeric_df.corr()
        fig5 = px.imshow(
            corr,
            title="Feature Correlation Heatmap",
            color_continuous_scale="Blues",
            text_auto=".2f",
        )
        fig5.update_layout(height=500)
        st.plotly_chart(fig5, use_container_width=True)

    # ════════════════════════════════════════
    # PAGE 3 — RISK PREDICTOR
    # ════════════════════════════════════════
    elif page == "🔍 Risk Predictor":

        st.title("🔍 Heart Disease Risk Predictor")
        st.markdown("Enter patient details below and click **Predict Risk**.")
        st.markdown("---")

        col_l, col_r = st.columns(2)

        with col_l:
            age     = st.slider("Age", 20, 80, 45)
            st.caption("Patient's age in years.")
            
            sex_str = st.selectbox("Sex", ["Male", "Female"])
            sex     = 1 if sex_str == "Male" else 0
            st.caption("Patient's biological sex.")

            cp_mapping = {
                "Typical Angina (No chest pain)": 0,
                "Atypical Angina (Chest pain during exercise)": 1,
                "Non-Anginal Pain (Occasional chest discomfort)": 2,
                "Asymptomatic (Frequent chest pain)": 3
            }
            cp_str = st.selectbox("Chest Pain Type", list(cp_mapping.keys()))
            cp = cp_mapping[cp_str]
            st.caption("Type of chest discomfort experienced during physical activity.")

            trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 120)
            st.caption("Resting blood pressure measured on admission.")
            
            chol     = st.slider("Cholesterol (mg/dL)", 100, 400, 200)
            st.caption("Serum cholesterol in mg/dL.")

            fbs_str = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No", "Yes"])
            fbs     = 1 if fbs_str == "Yes" else 0
            st.caption("Fasting blood sugar level relative to 120 mg/dL.")

            ecg_mapping = {
                "Normal": 0,
                "ST-T Abnormality": 1,
                "LV Hypertrophy": 2
            }
            ecg_str = st.selectbox("ECG Result", list(ecg_mapping.keys()))
            restecg = ecg_mapping[ecg_str]
            st.caption("Resting electrocardiographic results.")

        with col_r:
            thalach = st.slider("Maximum Heart Rate (bpm)", 60, 220, 150)
            st.caption("Maximum heart rate achieved during exercise.")

            exang_str = st.selectbox("Exercise Chest Pain", ["No", "Yes"])
            exang     = 1 if exang_str == "Yes" else 0
            st.caption("Exercise-induced angina.")

            oldpeak = st.slider("ST Depression During Exercise", 0.0, 6.0, 1.0, step=0.1)
            st.caption("ST depression induced by exercise relative to rest.")

            slope_mapping = {
                "Upsloping": 0,
                "Flat": 1,
                "Downsloping": 2
            }
            slope_str = st.selectbox("Slope of ST Segment", list(slope_mapping.keys()))
            slope = slope_mapping[slope_str]
            st.caption("The slope of the peak exercise ST segment.")

            ca = st.slider("Number of Blocked Vessels", 0, 4, 0)
            st.caption("Number of major vessels (0-3) colored by fluoroscopy.")

            thal_mapping = {
                "Normal": 1,
                "Fixed Defect": 2,
                "Reversible Defect": 3
            }
            thal_str = st.selectbox("Blood Condition", list(thal_mapping.keys()))
            thal = thal_mapping[thal_str]
            st.caption("Thalassemia blood condition.")

        st.markdown("---")
        predict_btn = st.button("🔍 Predict Risk")

        if predict_btn:
            try:
                result = predict_risk(
                    age, sex, cp, trestbps, chol, fbs,
                    restecg, thalach, exang, oldpeak, slope, ca, thal
                )
                risk_score = result["risk_score"]
                risk_level = result["risk_level"]
                confidence = result["confidence"]

                st.markdown("---")
                st.subheader("Prediction Results")

                # Coloured risk badge via custom CSS class
                badge_class = {
                    "Low Risk":      "low-risk",
                    "Moderate Risk": "moderate-risk",
                    "High Risk":     "high-risk",
                }[risk_level]
                st.markdown(
                    f'<span class="{badge_class}">{risk_level}</span>',
                    unsafe_allow_html=True
                )

                # Numeric risk score with progress bar
                st.markdown(f"**Risk Score:** {round(risk_score * 100, 1)}%")
                st.progress(float(risk_score))
                st.metric("Confidence", confidence)

                # Health factor analysis table
                st.markdown("#### Health Factor Analysis")

                def get_status(factor, value):
                    """Return Normal / Borderline / High for common clinical factors."""
                    if factor == "Cholesterol":
                        if value < 200:   return "Normal"
                        elif value < 240: return "Borderline"
                        else:             return "High"
                    elif factor == "Blood Pressure":
                        if value < 120:   return "Normal"
                        elif value < 140: return "Borderline"
                        else:             return "High"
                    elif factor == "Age":
                        return "Normal" if value < 55 else "Borderline"
                    elif factor == "Max Heart Rate":
                        return "Normal" if 60 <= value <= 100 else "Borderline"
                    return "Normal"

                factors_df = pd.DataFrame([
                    {"Factor": "Age",            "Your Value": age,
                     "Normal Range": "29–55",    "Status": get_status("Age", age)},
                    {"Factor": "Cholesterol",    "Your Value": f"{chol} mg/dL",
                     "Normal Range": "<200",     "Status": get_status("Cholesterol", chol)},
                    {"Factor": "Blood Pressure", "Your Value": f"{trestbps} mmHg",
                     "Normal Range": "<120",     "Status": get_status("Blood Pressure", trestbps)},
                    {"Factor": "Max Heart Rate", "Your Value": f"{thalach} bpm",
                     "Normal Range": "60–100",   "Status": get_status("Max Heart Rate", thalach)},
                ])
                st.dataframe(factors_df, use_container_width=True)

                # Contextual health message
                if risk_level == "Low Risk":
                    st.success(
                        "Your predicted risk is LOW. "
                        "Maintain a healthy lifestyle!"
                    )
                elif risk_level == "Moderate Risk":
                    st.warning(
                        "Your predicted risk is MODERATE. "
                        "Consider consulting a doctor."
                    )
                else:
                    st.error(
                        "Your predicted risk is HIGH. "
                        "Please consult a cardiologist immediately."
                    )

            except Exception as e:
                st.error(f"Prediction error: {e}")

    # ════════════════════════════════════════
    # PAGE 4 — FITNESS TRACKER
    # ════════════════════════════════════════
    elif page == "🏃 Fitness Tracker":

        st.title("🏃 Fitness Tracker")
        st.markdown("Track your fitness goals, calculate calorie balance, and get personalized recommendations.")
        st.markdown("---")

        st.subheader("1. Profile & Goals")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            age = st.number_input("Age", min_value=10, max_value=120, value=30)
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with col3:
            height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0)
        with col4:
            weight = st.number_input("Weight (kg)", min_value=30.0, max_value=300.0, value=70.0)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            goal = st.selectbox("Goal", ["Fat Loss", "Muscle Gain", "Maintain Weight"])
        with col_g2:
            activity_level = st.selectbox("Activity Level", [
                "Sedentary", "Lightly Active", "Moderately Active", "Very Active"
            ])

        st.markdown("---")
        st.subheader("2. Daily Activity & Intake")
        col_a1, col_a2, col_a3, col_a4 = st.columns(4)
        with col_a1:
            workout_type = st.selectbox("Workout Type", [
                "Running", "Walking", "Cycling", "Gym", "HIIT", "Yoga", "None"
            ])
        with col_a2:
            workout_duration = st.number_input("Workout Duration (minutes)", min_value=0, max_value=300, value=45)
        with col_a3:
            daily_steps = st.number_input("Daily Steps", min_value=0, value=8000)
        with col_a4:
            calories_consumed = st.number_input("Calories Consumed Today", min_value=0, value=2000)

        # ── Calculations ──
        # BMI
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        
        if bmi < 18.5:
            bmi_cat = "Underweight"
        elif 18.5 <= bmi < 25:
            bmi_cat = "Normal"
        elif 25 <= bmi < 30:
            bmi_cat = "Overweight"
        else:
            bmi_cat = "Obese"

        # BMR (Mifflin-St Jeor)
        if gender == "Male":
            bmr = 10 * weight + 6.25 * height - 5 * age + 5
        else:
            bmr = 10 * weight + 6.25 * height - 5 * age - 161

        # Activity Multiplier
        activity_multipliers = {
            "Sedentary": 1.2,
            "Lightly Active": 1.375,
            "Moderately Active": 1.55,
            "Very Active": 1.725
        }
        daily_calorie_needs = bmr * activity_multipliers[activity_level]

        # Calories Burned (Estimation)
        # MET values approx
        met_values = {
            "Running": 9.8,
            "Walking": 3.8,
            "Cycling": 7.5,
            "Gym": 6.0,
            "HIIT": 8.0,
            "Yoga": 3.0,
            "None": 0.0
        }
        # Calories Burned = Duration(min) * (MET * 3.5 * weight) / 200
        workout_calories_burned = workout_duration * (met_values[workout_type] * 3.5 * weight) / 200
        
        # Add basic step calories approx (0.04 calories per step)
        step_calories = daily_steps * 0.04
        
        total_calories_burned = bmr + workout_calories_burned + step_calories if activity_level == "Sedentary" else daily_calorie_needs + workout_calories_burned + (max(0, daily_steps - 5000) * 0.04)
        
        # To avoid double counting baseline activity vs workout/steps in a simple model:
        # We will use daily_calorie_needs (which includes baseline activity) + workout explicitly added
        total_out = daily_calorie_needs + workout_calories_burned
        calorie_balance = calories_consumed - total_out

        # ── Display Results ──
        st.markdown("---")
        st.subheader("📊 Your Fitness Summary")
        
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("BMI Score", f"{bmi:.1f}", bmi_cat, delta_color="off")
        rc2.metric("Daily Calories Needed", f"{int(daily_calorie_needs)} kcal")
        rc3.metric("Calories Burned (Workout)", f"{int(workout_calories_burned)} kcal")
        
        balance_label = "Surplus" if calorie_balance > 0 else "Deficit"
        balance_val = f"{int(abs(calorie_balance))} kcal {balance_label}"
        if goal == "Fat Loss" and calorie_balance < 0:
            delta = f"{int(calorie_balance)} kcal"
        elif goal == "Muscle Gain" and calorie_balance > 0:
            delta = f"+{int(calorie_balance)} kcal"
        else:
            delta = "Needs adjustment"
            
        rc4.metric("Calorie Balance", balance_val, delta=delta, delta_color="normal" if "adjust" not in delta else "off")

        # Charts
        st.markdown("#### Calorie Balance Overview")
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            # Bar chart Calories In vs Out
            bal_df = pd.DataFrame({
                "Category": ["Calories In", "Calories Out"],
                "Amount (kcal)": [calories_consumed, total_out]
            })
            fig_bal = px.bar(bal_df, x="Category", y="Amount (kcal)", color="Category",
                             color_discrete_sequence=["#E24B4A", "#1D9E75"],
                             title="Calories Consumed vs Burned")
            st.plotly_chart(fig_bal, use_container_width=True)
            
        with chart_col2:
            # Projected Weight Change over 30 days
            # 1 kg fat = approx 7700 kcal
            daily_change_kg = calorie_balance / 7700
            days = np.arange(1, 31)
            projected_weights = weight + (daily_change_kg * days)
            
            proj_df = pd.DataFrame({
                "Day": days,
                "Projected Weight (kg)": projected_weights
            })
            fig_proj = px.line(proj_df, x="Day", y="Projected Weight (kg)",
                               title="Projected Weight (30 Days)",
                               line_shape="spline")
            # Update y-axis range to zoom in slightly
            fig_proj.update_yaxes(range=[min(projected_weights)-1, max(projected_weights)+1])
            st.plotly_chart(fig_proj, use_container_width=True)

        # Recommendations
        st.markdown("---")
        st.subheader("💡 Goal-Based Recommendations")
        
        if goal == "Fat Loss":
            st.info("""
            **Recommendations for Fat Loss:**
            - Maintain a **calorie deficit** (consume 300-500 kcal less than you burn).
            - Incorporate **cardio workouts** (Running, HIIT, Cycling).
            - Hit a **daily step target** of 8,000–10,000 steps.
            - Ensure adequate protein intake to preserve muscle mass.
            """)
        elif goal == "Muscle Gain":
            st.success("""
            **Recommendations for Muscle Gain:**
            - Maintain a **calorie surplus** (consume 200-500 kcal more than you burn).
            - Prioritize **strength training** (Gym) over excessive cardio.
            - Eat a **higher protein intake** (1.6g - 2.2g per kg of body weight).
            - Ensure adequate rest and recovery between gym sessions.
            """)
        elif goal == "Maintain Weight":
            st.warning("""
            **Recommendations for Maintenance:**
            - Maintain a **balanced calorie intake** matching your daily burn.
            - Engage in **moderate activity** to keep your cardiovascular system healthy.
            - Continue tracking to ensure you don't accidentally slip into a prolonged deficit or surplus.
            """)

    # ════════════════════════════════════════
    # PAGE 5 — MEAL PLANNER
    # ════════════════════════════════════════
    elif page == "🥗 Meal Planner":

        st.title("🥗 Meal Planner")
        st.markdown("Generate a custom daily meal plan tailored to your dietary preferences and health goals.")
        st.markdown("---")

        st.subheader("1. Your Preferences")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            diet_pref = st.selectbox("Diet Preference", ["Vegetarian", "Non-Vegetarian"])
        with col2:
            goal = st.selectbox("Goal", ["Fat Loss", "Muscle Gain", "Maintain Weight"])
        with col3:
            daily_calories = st.number_input("Daily Calorie Target (kcal)", min_value=500, max_value=5000, value=2000, step=50)

        st.markdown("---")
        generate_btn = st.button("Generate Meal Plan")

        if generate_btn:
            st.subheader("🍽️ Your Daily Meal Plan")
            
            # Simple heuristic: Split daily calories across 4 meals (roughly 25% each, or 25-30-15-30)
            cals_breakfast = int(daily_calories * 0.25)
            cals_lunch     = int(daily_calories * 0.30)
            cals_snacks    = int(daily_calories * 0.15)
            cals_dinner    = int(daily_calories * 0.30)

            if diet_pref == "Vegetarian":
                breakfast_item = "Oatmeal with fresh fruits and a sprinkle of chia seeds"
                lunch_item     = "Brown rice with lentils (dal) and mixed vegetables"
                snacks_item    = "Greek yogurt with a handful of mixed nuts"
                dinner_item    = "Vegetable soup with high-fiber whole wheat roti"
                
                # Adjust string based on goal
                if goal == "Muscle Gain":
                    breakfast_item = "High-protein oatmeal with whey, fresh fruits and chia seeds"
                    lunch_item     = "Brown rice with paneer (cottage cheese), lentils and mixed vegetables"
            else:
                breakfast_item = "Egg white omelette with whole wheat toast and spinach"
                lunch_item     = "Grilled chicken breast with quinoa and steamed broccoli"
                snacks_item    = "Boiled eggs with a piece of fruit"
                dinner_item    = "Baked fish fillet with roasted sweet potatoes and green beans"
                
                # Adjust string based on goal
                if goal == "Muscle Gain":
                    breakfast_item = "Whole egg omelette with whole wheat toast, turkey bacon and spinach"
                    lunch_item     = "Double portion of grilled chicken with brown rice and broccoli"

            # Display as Streamlit elements instead of markdown for a robust dashboard look.
            meal_cols = st.columns(4)
            
            with meal_cols[0]:
                st.markdown("#### 🍳 Breakfast")
                st.info(breakfast_item)
                st.metric("Target Calories", f"{cals_breakfast} kcal")

            with meal_cols[1]:
                st.markdown("#### 🍱 Lunch")
                st.success(lunch_item)
                st.metric("Target Calories", f"{cals_lunch} kcal")

            with meal_cols[2]:
                st.markdown("#### 🍎 Snacks")
                st.warning(snacks_item)
                st.metric("Target Calories", f"{cals_snacks} kcal")

            with meal_cols[3]:
                st.markdown("#### 🍲 Dinner")
                st.error(dinner_item) # use error colour (red) for visual distinction, not an actual error
                st.metric("Target Calories", f"{cals_dinner} kcal")
                
            st.markdown("---")
            st.progress(1.0, text=f"Total Target Met: {int(daily_calories)} kcal")
            

    # ════════════════════════════════════════
    # PAGE 6 — MODEL PERFORMANCE
    # ════════════════════════════════════════
    elif page == "📈 Model Performance":

        st.title("📈 Model Performance")
        st.markdown("---")

        # ── Load saved metrics ──
        metrics_path = os.path.join("models", "model_metrics.json")
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
        except Exception:
            st.error("Metrics not found. Please run: python model.py first.")
            st.stop()

        # 3 top-level metric cards
        c1, c2, c3 = st.columns(3)
        c1.metric("Best Model",    metrics["best_model_name"])
        c2.metric("Test Accuracy", f"{round(metrics['test_accuracy'] * 100, 1)}%")
        c3.metric("ROC-AUC Score", f"{round(metrics['roc_auc'] * 100, 1)}%")

        st.markdown("---")

        # Classification report in expander
        report_path = os.path.join("models", "classification_report.txt")
        with st.expander("Classification Report"):
            try:
                with open(report_path) as f:
                    st.text(f.read())
            except Exception:
                st.warning("Classification report not found.")

        # Confusion matrix
        st.subheader("Confusion Matrix")
        try:
            model_cm, scaler_cm = load_model_and_scaler()
            df_cm = load_dataset()
            from preprocess import clean_data, encode_features, split_data
            from sklearn.metrics import confusion_matrix
            df_cm = clean_data(df_cm)
            df_cm = encode_features(df_cm)
            _, X_test_cm, _, y_test_cm = split_data(df_cm)
            X_test_scaled_cm = scaler_cm.transform(X_test_cm)
            y_pred_cm = model_cm.predict(X_test_scaled_cm)
            cm = confusion_matrix(y_test_cm, y_pred_cm)
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                title="Confusion Matrix",
                labels={"x": "Predicted", "y": "Actual"},
                x=["No Disease", "Heart Disease"],
                y=["No Disease", "Heart Disease"],
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate confusion matrix: {e}")

        # Feature importance (tree-based models only)
        st.subheader("Feature Importance")
        try:
            model_fi, _ = load_model_and_scaler()
            if hasattr(model_fi, "feature_importances_"):
                df_full  = load_dataset()
                features    = df_full.drop("target", axis=1).columns.tolist()
                importances = model_fi.feature_importances_
                fi_df = pd.DataFrame({
                    "Feature":    features,
                    "Importance": importances
                }).sort_values("Importance", ascending=True).tail(10)
                fig_fi = px.bar(
                    fi_df,
                    x="Importance", y="Feature",
                    orientation="h",
                    title="Top 10 Feature Importances",
                    color="Importance",
                    color_continuous_scale="Blues",
                )
                st.plotly_chart(fig_fi, use_container_width=True)
            else:
                st.info(
                    "Feature importance not available "
                    "for Logistic Regression."
                )
        except Exception as e:
            st.warning(f"Could not load feature importances: {e}")

        st.caption(
            f"Model trained on UCI Heart Disease Dataset · "
            f"{metrics['best_model_name']}"
        )


# ── Global crash guard ──
try:
    run_app()
except Exception as e:
    st.error("An unexpected error occurred.")
    st.exception(e)
