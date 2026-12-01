import streamlit as st
import requests
import plotly.express as px
import pandas as pd

# ---------------- CONFIG ----------------
API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="HeartAI | Dashboard",
    page_icon="❤️",
    layout="wide"
)

# ---------------- STYLE ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #f0f2f6;
}
[data-testid="stSidebar"] {
    background-color: #11151d;
}
div[data-testid="stMetric"] {
    background: #191e29;
    border: 1px solid #292f3a;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("❤️ HeartAI")
st.sidebar.caption("Educational ML Prototype")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Risk Prediction", "About Model"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Research & portfolio project")


# ---------------- MODEL METRICS ----------------
# These values are carried over from the project's earlier evaluation.
# Verify them against your notebook before publishing the repository.
accuracy = 0.885246
roc_auc = 0.966502
precision = 0.84
recall = 0.93
f1_score = 0.88


# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.title("❤️ HeartAI")
    st.caption("Machine Learning Prototype for Heart Disease Classification")

    st.markdown("""
    HeartAI is an educational machine-learning application that demonstrates
    a binary classification workflow using a trained Logistic Regression model.
    It accepts a set of input features and returns a model prediction with
    feature-level contributions.
    """)

    st.info(
        "This is a research and portfolio prototype. It is not a medical "
        "diagnostic tool and should not be used for clinical decisions."
    )

    st.subheader("Model Evaluation Snapshot")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("ROC-AUC", f"{roc_auc:.4f}")
    col3.metric("Precision", f"{precision:.2f}")
    col4.metric("Recall", f"{recall:.2f}")

    performance = pd.DataFrame({
        "Metric": ["Accuracy", "ROC-AUC", "Precision", "Recall", "F1 Score"],
        "Score": [accuracy, roc_auc, precision, recall, f1_score]
    })

    fig_performance = px.bar(
        performance,
        x="Metric",
        y="Score",
        range_y=[0, 1],
        template="plotly_dark",
        title="Reported Model Evaluation Metrics"
    )
    fig_performance.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117"
    )
    st.plotly_chart(fig_performance, use_container_width=True)

    st.caption(
        "Metrics are retained from the project's previous evaluation and "
        "must be verified against the original evaluation notebook before "
        "they are treated as final."
    )

    st.markdown("---")
    st.subheader("Project Architecture")

    col1, col2, col3 = st.columns(3)
    col1.markdown("### 🧠 Model")
    col1.write("Scikit-learn Logistic Regression pipeline")

    col2.markdown("### ⚙️ Backend")
    col2.write("FastAPI prediction API")

    col3.markdown("### 💻 Frontend")
    col3.write("Streamlit dashboard")

    st.markdown("---")
    st.subheader("Project Workflow")
    st.markdown("""
    1. Enter feature values in the Risk Prediction page.
    2. Streamlit sends the input to the FastAPI endpoint.
    3. The model processes the input through its preprocessing pipeline.
    4. The API returns a prediction, probability output, and top feature contributions.
    5. The dashboard displays the result and explanation.
    """)


# ---------------- PREDICTION ----------------
elif page == "Risk Prediction":

    st.title("🫀 Heart Disease Prediction")
    st.caption("Enter feature values to obtain an output from the trained model.")

    with st.form("prediction_form"):

        st.subheader("Input Features")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=55)

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
            )

            cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])

            trestbps = st.number_input(
                "Resting Blood Pressure", min_value=50, max_value=250, value=130
            )

            chol = st.number_input(
                "Cholesterol", min_value=50, max_value=600, value=250
            )

            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
            restecg = st.selectbox("Resting ECG", [0, 1, 2])

        with col2:
            thalach = st.number_input(
                "Maximum Heart Rate", min_value=50, max_value=250, value=150
            )

            exang = st.selectbox("Exercise Induced Angina", [0, 1])

            oldpeak = st.number_input(
                "Oldpeak", min_value=0.0, max_value=10.0, value=1.0, step=0.1
            )

            slope = st.selectbox("Slope", [0, 1, 2])
            ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
            thal = st.selectbox("Thal", [0, 1, 2, 3])

        submitted = st.form_submit_button(
            "Run Prediction", use_container_width=True
        )

    if submitted:

        payload = {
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
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:
            with st.spinner("Running model prediction..."):
                response = requests.post(API_URL, json=payload, timeout=30)

            if response.status_code == 200:
                result = response.json()

                st.markdown("---")
                st.subheader("Prediction Output")

                prediction = result.get("prediction")
                probability = result.get("probability")
                interpretation = result.get("interpretation", "")
                disclaimer = result.get("disclaimer", "")

                if prediction == 1:
                    st.error("Model output: Class 1")
                else:
                    st.success("Model output: Class 0")

                if probability is not None:
                    st.metric(
                        "Model probability output for class 1",
                        f"{float(probability) * 100:.2f}%"
                    )
                    st.progress(
                        min(max(float(probability), 0.0), 1.0)
                    )

                if interpretation:
                    st.info(interpretation)

                # -------- EXPLAINABLE AI --------
                explanation = result.get("top_contributing_features", [])

                if explanation:
                    st.markdown("---")
                    st.subheader("🔍 Model Explanation")

                    st.caption(
                        "The features below have the largest absolute "
                        "contributions to this input's Logistic Regression "
                        "linear score. Positive contributions push toward "
                        "class 1; negative contributions push toward class 0. "
                        "These are model associations, not causal or medical "
                        "explanations."
                    )

                    explanation_df = pd.DataFrame(explanation)

                    if {"feature", "contribution"}.issubset(
                        explanation_df.columns
                    ):
                        explanation_df["feature"] = (
                            explanation_df["feature"]
                            .astype(str)
                            .str.replace("num__", "", regex=False)
                            .str.replace("cat__", "", regex=False)
                        )

                        explanation_df = explanation_df.sort_values(
                            "contribution",
                            key=lambda values: values.abs(),
                            ascending=True
                        )

                        fig_explanation = px.bar(
                            explanation_df,
                            x="contribution",
                            y="feature",
                            orientation="h",
                            template="plotly_dark",
                            title="Feature Contributions to Linear Score"
                        )
                        fig_explanation.update_layout(
                            paper_bgcolor="#0e1117",
                            plot_bgcolor="#0e1117",
                            xaxis_title="Contribution (signed)",
                            yaxis_title="Feature"
                        )
                        st.plotly_chart(
                            fig_explanation,
                            use_container_width=True
                        )

                        st.dataframe(
                            explanation_df,
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.warning(
                            "The API returned an unexpected explanation format."
                        )
                else:
                    st.warning(
                        "No feature explanations were returned by the API. "
                        "Check that the updated backend is running."
                    )

                if disclaimer:
                    st.caption(disclaimer)

                st.warning(
                    "This application is an educational prototype, not a "
                    "medical diagnosis. Do not use its output for clinical "
                    "decisions."
                )

            else:
                st.error(f"API Error: {response.status_code}")
                st.code(response.text)

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to FastAPI. Make sure the backend is running."
            )

        except Exception as e:
            st.error(f"Unexpected error: {e}")


# ---------------- ABOUT MODEL ----------------
elif page == "About Model":

    st.title("🧠 About the HeartAI Model")

    st.markdown("""
    ### Project Overview

    HeartAI is an educational machine-learning project that demonstrates
    binary classification using a heart-disease dataset.

    ### Model & Technology

    - **Classifier:** Logistic Regression
    - **Classification:** Binary classification
    - **Preprocessing:** Imputation, scaling, and one-hot encoding
    - **Machine learning:** Scikit-learn
    - **Backend:** FastAPI
    - **Frontend:** Streamlit

    ### Reported Evaluation Metrics

    | Metric | Value |
    |---|---:|
    | Accuracy | 88.52% |
    | ROC-AUC | 0.9665 |
    | Precision | 0.84 |
    | Recall | 0.93 |
    | F1 Score | 0.88 |

    These metrics are carried over from the project's earlier evaluation.
    They must be checked against the original notebook and test-set results
    before final publication.

    ### Input Features

    - Age
    - Sex
    - Chest pain type (cp)
    - Resting blood pressure (trestbps)
    - Cholesterol (chol)
    - Fasting blood sugar (fbs)
    - Resting ECG (restecg)
    - Maximum heart rate (thalach)
    - Exercise-induced angina (exang)
    - Oldpeak
    - Slope
    - Number of major vessels (ca)
    - Thal

    ### Explainability

    HeartAI displays the largest signed feature contributions calculated
    using the transformed input and Logistic Regression coefficients.
    These contributions describe how features affect the model's linear
    score for an individual input. They are not causal explanations and
    should not be interpreted as medical advice.

    ### Disclaimer

    HeartAI is an educational research prototype and is not a medical
    diagnostic system. Its outputs must not be used for clinical decisions.
    """)

    st.markdown("---")
    st.caption("HeartAI | Machine Learning Portfolio Project")
