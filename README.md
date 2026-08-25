# 🔋 EV Battery Failure Prediction

A machine learning-powered Streamlit application that predicts electric vehicle battery failure risk using 67 telemetry, usage, and environmental features.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Details](#-model-details)
- [Input Features](#-input-features)
- [Risk Level Logic](#-risk-level-logic)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

---

## 📖 Overview

This app predicts whether an EV battery is likely to fail based on real-time and historical data such as state of health, thermal behavior, charging habits, and driving patterns. It supports both **single-record** predictions (via form input) and **batch predictions** (via CSV upload), and reports a probability-based risk level for each prediction.

Built as part of a machine learning course project, this app wraps a trained scikit-learn pipeline (including preprocessing) inside an interactive Streamlit interface.

---

## ✨ Features

<details>
<summary><strong>🔮 Single Prediction</strong></summary>
<br>

Enter battery and vehicle data manually, or **load a real sample row from the dataset** to auto-fill all fields instantly instead of typing 67 values by hand. Get an instant prediction with failure probability and risk level.

</details>

<details>
<summary><strong>📁 Batch Prediction</strong></summary>
<br>

Upload a CSV containing multiple battery records and get predictions for all of them at once, with a downloadable results file including `Predicted_Class`, `Failure_Probability`, and `Risk_Level` columns.

</details>

<details>
<summary><strong>ℹ️ Model Information</strong></summary>
<br>

View the full list of expected input features, model file path, model classes, and confirmation that the model loaded correctly — useful for debugging and transparency.

</details>

---

## 🗂 Project Structure

```
EV battery failure prediction/
│
├── Dataset/
│   ├── ev_battery_failure_dataset.csv    # Training data
│   ├── data_dictionary.csv               # Feature explanations
│   └── feature_descriptions.md
│
├── models/
│   └── ev_battery_failure_model.joblib   # Trained pipeline (preprocessing + model)
│
├── app.py                                # Streamlit application
├── model_features.txt                    # Exact 67 feature names, in order
├── final_test_metrics.csv                # Held-out test set performance
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/ev-battery-failure-prediction.git
cd ev-battery-failure-prediction

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

> ⚠️ **Version matters.** This model was trained with `scikit-learn==1.6.1`. If your installed version doesn't match, `joblib.load()` will throw an internal attribute error. See [Troubleshooting](#-troubleshooting) below.

---

## 🚀 Usage

```bash
streamlit run app.py
```

Then open the app in your browser (usually `http://localhost:8501`).

| Tab | What it does |
|---|---|
| 🔮 Single Prediction | Predict one battery record; supports loading a sample row |
| 📁 Batch Prediction | Upload a CSV, predict many records at once, download results |
| ℹ️ Model Information | View expected features and model metadata |

---

## 🧠 Model Details

- **Type:** Trained scikit-learn pipeline (preprocessing + classifier bundled together)
- **Classes:** `0` = No Failure, `1` = Failure
- **Output:** Class prediction + failure probability (%)
- **Preprocessing:** Handled automatically inside the pipeline — no manual encoding/scaling needed before prediction

---

## 📊 Input Features

The model expects **67 input features**, spanning five categories:

| Category | Example Features |
|---|---|
| 🚗 Vehicle Info | `vehicle_brand`, `vehicle_model`, `vehicle_age_years`, `odometer_km` |
| 🔋 Battery Health | `state_of_health`, `battery_health_percent`, `internal_resistance`, `voltage_imbalance` |
| ⚡ Charging Behavior | `fast_charge_ratio`, `overnight_charging_ratio`, `average_charging_time` |
| 🛣️ Driving Behavior | `aggressive_acceleration_score`, `hard_braking_score`, `daily_distance` |
| 🌡️ Environment | `average_ambient_temperature`, `humidity`, `altitude`, `terrain_type` |

Full list available in [`model_features.txt`](./model_features.txt) or the app's **Model Information** tab.

---

## 🚦 Risk Level Logic

| Failure Probability | Risk Level |
|---|---|
| ≥ 75% | 🔴 HIGH |
| 40% – 74.99% | 🟡 MEDIUM |
| < 40% | 🟢 LOW |

---

## 🛠 Troubleshooting

<details>
<summary><strong>❌ "Could not load the trained model" / <code>_RemainderColsList</code> error</strong></summary>
<br>

This means your installed scikit-learn version doesn't match the version the model was trained with.

```bash
pip show scikit-learn
pip install scikit-learn==1.6.1
```

Restart Streamlit after installing.

</details>

<details>
<summary><strong>❌ Batch Prediction says "missing required features"</strong></summary>
<br>

Your CSV columns must match `model_features.txt` exactly. Common causes:
- Extra columns present (e.g. an ID column or the target/label column) — drop them.
- Column name typos or casing mismatches.

</details>

<details>
<summary><strong>⬜ Blank page when opening localhost:8501</strong></summary>
<br>

- Check the terminal running `streamlit run app.py` for a Python traceback.
- Hard refresh the browser (`Ctrl+Shift+R`).
- Try an incognito window with extensions disabled — some browser extensions block Streamlit's WebSocket connection.

</details>

---

## 🗺 Roadmap

- [ ] Feature importance analysis to identify the top predictive features
- [ ] Retrain a lighter model requiring fewer manual inputs
- [ ] Add SHAP-based explanations for individual predictions
- [ ] Deploy to Streamlit Community Cloud

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.

---

## 📄 License

This project is licensed under the MIT License — see the `LICENSE` file for details.
