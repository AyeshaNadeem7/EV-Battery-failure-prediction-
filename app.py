import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Battery Failure Prediction",
    page_icon="🔋",
    layout="wide"
)


# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "ev_battery_failure_model.joblib"
FEATURE_FILE = BASE_DIR / "model_features.txt"


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# ============================================================
# GET FEATURE NAMES
# ============================================================

def get_feature_names(model):

    # First try feature_names_in_ from the complete sklearn pipeline
    if hasattr(model, "feature_names_in_"):

        return [
            str(feature)
            for feature in model.feature_names_in_
        ]

    # Try steps inside Pipeline
    if hasattr(model, "named_steps"):

        for step_name, step in model.named_steps.items():

            if hasattr(step, "feature_names_in_"):

                return [
                    str(feature)
                    for feature in step.feature_names_in_
                ]

    # Fallback to model_features.txt
    if FEATURE_FILE.exists():

        with open(FEATURE_FILE, "r", encoding="utf-8") as file:

            features = [
                line.strip()
                for line in file.readlines()
                if line.strip()
            ]

        return features

    return []


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = load_model()

except Exception as error:

    st.error("❌ Could not load the trained model.")

    st.code(str(error))

    error_text = str(error)

    if "_RemainderColsList" in error_text or "Can't get attribute" in error_text:

        # This specific error means the model was pickled with a newer/older
        # scikit-learn than what's installed right now. joblib/pickle stores
        # references to internal sklearn classes, so the installed version
        # must match (or be compatible with) the version used at training time.
        try:
            import sklearn
            installed_version = sklearn.__version__
        except Exception:
            installed_version = "unknown"

        st.warning(
            "**This is a scikit-learn version mismatch, not a missing-file problem.**\n\n"
            f"Installed scikit-learn version: `{installed_version}`\n\n"
            "The model was saved (pickled) using a different scikit-learn version "
            "than the one currently installed in this environment.\n\n"
            "**To fix it:**\n"
            "1. Check the scikit-learn version used when the model was trained "
            "(e.g. on Kaggle, run `import sklearn; print(sklearn.__version__)`).\n"
            "2. Match it locally: `pip install scikit-learn==<that_version>` "
            "(or `pip install --upgrade scikit-learn` if the training version is newer).\n"
            "3. Pin that exact version in `requirements.txt` so this doesn't happen again.\n"
            "4. Restart Streamlit after installing."
        )

    else:

        st.info(
            "Make sure your model is located at:\n"
            "models/ev_battery_failure_model.joblib"
        )

    st.stop()


# ============================================================
# GET FEATURES
# ============================================================

feature_names = get_feature_names(model)


if len(feature_names) == 0:

    st.error("❌ Could not determine the model input features.")

    st.info(
        "Make sure model_features.txt exists in your project folder."
    )

    st.stop()


# ============================================================
# HEADER
# ============================================================

st.title("🔋 EV Battery Failure Prediction")

st.write(
    "Machine Learning system for predicting electric vehicle "
    "battery failure."
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📊 Model Information")

    st.write(
        f"**Number of input features:** {len(feature_names)}"
    )

    st.write(
        "**Model:** Trained EV Battery Failure Model"
    )

    st.write(
        "**Model file:** ev_battery_failure_model.joblib"
    )

    st.divider()

    st.info(
        "The application uses the preprocessing pipeline "
        "stored inside the trained model."
    )


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔮 Single Prediction",
        "📁 Batch Prediction",
        "ℹ️ Model Information"
    ]
)


# ============================================================
# SINGLE PREDICTION
# ============================================================

with tab1:

    st.header("🔮 Battery Failure Prediction")

    st.write(
        "Enter the battery information below."
    )

    user_input = {}

    # Create two columns for cleaner UI
    col1, col2 = st.columns(2)

    for index, feature in enumerate(feature_names):

        if index % 2 == 0:

            with col1:

                user_input[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.4f"
                )

        else:

            with col2:

                user_input[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.4f"
                )


    st.divider()


    if st.button(
        "🔍 Predict Battery Failure",
        type="primary",
        use_container_width=True
    ):

        try:

            # Create DataFrame in EXACT feature order
            input_data = pd.DataFrame(
                [user_input],
                columns=feature_names
            )


            # Make prediction
            prediction = model.predict(input_data)[0]


            # Display result
            st.subheader("Prediction Result")


            # Probability if available
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                classes = list(model.classes_)


                # Find probability for class 1
                if 1 in classes:

                    failure_index = classes.index(1)

                    failure_probability = probabilities[
                        failure_index
                    ]

                else:

                    failure_probability = probabilities[-1]


                probability_percentage = (
                    failure_probability * 100
                )


                # Risk level
                if probability_percentage >= 75:

                    risk = "🔴 HIGH RISK"

                elif probability_percentage >= 40:

                    risk = "🟡 MEDIUM RISK"

                else:

                    risk = "🟢 LOW RISK"


                # Result columns
                result_col1, result_col2, result_col3 = st.columns(3)


                with result_col1:

                    st.metric(
                        "Predicted Class",
                        str(prediction)
                    )


                with result_col2:

                    st.metric(
                        "Failure Probability",
                        f"{probability_percentage:.2f}%"
                    )


                with result_col3:

                    st.metric(
                        "Risk Level",
                        risk
                    )


                st.progress(
                    min(
                        max(
                            float(failure_probability),
                            0.0
                        ),
                        1.0
                    )
                )


                if prediction == 1:

                    st.error(
                        "⚠️ The model predicts a possible battery failure."
                    )

                else:

                    st.success(
                        "✅ The model predicts normal battery operation."
                    )


            else:

                st.success(
                    f"Predicted class: {prediction}"
                )


        except Exception as error:

            st.error(
                "❌ Prediction failed."
            )

            st.exception(error)


# ============================================================
# BATCH PREDICTION
# ============================================================

with tab2:

    st.header("📁 Batch Prediction")

    st.write(
        "Upload a CSV containing the same input features "
        "used when training the model."
    )


    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )


    if uploaded_file is not None:

        try:

            data = pd.read_csv(
                uploaded_file
            )


            st.subheader("Uploaded Data")

            st.dataframe(
                data.head(10),
                use_container_width=True
            )


            # Check missing features
            missing_features = [
                feature
                for feature in feature_names
                if feature not in data.columns
            ]


            if len(missing_features) > 0:

                st.error(
                    "❌ Your CSV is missing required features."
                )

                st.write(
                    "Missing columns:"
                )

                for feature in missing_features:

                    st.write(
                        f"- {feature}"
                    )

            else:

                # Keep only the features used by the model
                X = data[
                    feature_names
                ].copy()


                # Predictions
                predictions = model.predict(X)


                # Add prediction column
                results = data.copy()

                results[
                    "Predicted_Class"
                ] = predictions


                # Probability
                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(X)

                    classes = list(model.classes_)


                    if 1 in classes:

                        failure_index = classes.index(1)

                    else:

                        failure_index = (
                            probabilities.shape[1] - 1
                        )


                    failure_probabilities = (
                        probabilities[:, failure_index]
                    )


                    results[
                        "Failure_Probability"
                    ] = (
                        failure_probabilities * 100
                    ).round(2)


                    # Risk
                    def calculate_risk(probability):

                        if probability >= 75:

                            return "HIGH"

                        elif probability >= 40:

                            return "MEDIUM"

                        else:

                            return "LOW"


                    results[
                        "Risk_Level"
                    ] = [
                        calculate_risk(
                            probability
                        )
                        for probability in (
                            failure_probabilities * 100
                        )
                    ]


                st.success(
                    f"✅ Predictions generated for "
                    f"{len(results)} records."
                )


                st.subheader(
                    "Prediction Results"
                )


                st.dataframe(
                    results,
                    use_container_width=True
                )


                # Download predictions
                csv = results.to_csv(
                    index=False
                ).encode("utf-8")


                st.download_button(
                    label="⬇️ Download Predictions",
                    data=csv,
                    file_name="battery_failure_predictions.csv",
                    mime="text/csv"
                )


        except Exception as error:

            st.error(
                "❌ Could not process the CSV."
            )

            st.exception(error)


# ============================================================
# MODEL INFORMATION
# ============================================================

with tab3:

    st.header("ℹ️ Model Information")


    st.write(
        "The following features are expected by the trained model:"
    )


    feature_table = pd.DataFrame(
        {
            "Feature": feature_names
        }
    )


    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )


    st.divider()


    st.subheader(
        "Trained Model"
    )


    st.code(
        str(MODEL_PATH)
    )


    st.success(
        "✅ Trained model loaded successfully."
    )


    # Display model classes
    if hasattr(model, "classes_"):

        st.write(
            "**Model classes:**",
            list(model.classes_)
        )


    st.divider()


    st.info(
        "The joblib file contains the trained model. "
        "If your Kaggle training pipeline included preprocessing, "
        "that preprocessing is automatically used during prediction."
    )