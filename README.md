# Diabetes Risk Assessment
### AI-Powered Clinical Decision Support Tool
*College AI Project — Machine Learning with the Pima Indians Diabetes Database*

---

## Overview

This project applies supervised machine learning to predict diabetes risk in patients using the Pima Indians Diabetes Database from the UCI Machine Learning Repository. It is built as an interactive web dashboard using Python and Streamlit, combining data exploration, model evaluation, and a real-time risk assessment tool.

The best-performing model (Random Forest Classifier) achieved **76.6% accuracy**, outperforming Logistic Regression and SVM on the same dataset.

---

## Features

| Page | Description |
|---|---|
| **Dashboard** | Dataset overview, outcome distribution, age histogram, glucose vs BMI scatter, feature averages |
| **Data Explorer** | Filterable patient table, feature correlation heatmap, per-feature distribution plots, dataset statistics |
| **Risk Assessment** | Enter patient measurements and generate an AI-assisted diabetes risk prediction with probability gauge |
| **Model Performance** | Accuracy comparison across 3 models, confusion matrix, feature importance, classification report, train/test split |

---

## Dataset

- **Name:** Pima Indians Diabetes Database
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/diabetes)
- **Records:** 768 patients (all female, age ≥ 21, of Pima Indian heritage)
- **Features:** 8 clinical measurements
- **Target:** Binary — Diabetic (1) / Healthy (0)
- **Class distribution:** 268 diabetic (34.9%) · 500 healthy (65.1%)

### Features

| Feature | Description | Unit |
|---|---|---|
| Pregnancies | Number of times pregnant | count |
| Glucose | 2-hour plasma glucose (oral tolerance test) | mg/dL |
| BloodPressure | Diastolic blood pressure | mmHg |
| SkinThickness | Triceps skinfold thickness | mm |
| Insulin | 2-hour serum insulin | µU/mL |
| BMI | Body Mass Index | kg/m² |
| DiabetesPedigreeFunction | Genetic risk score from family history | — |
| Age | Patient age | years |

> **Data Quality Note:** Zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are physiologically impossible and represent missing data. These are treated as NaN in all visualisations and statistics. The raw values are passed to the ML model as-is (the scaler handles normalisation).

---

## Models Compared

| Model | Accuracy |
|---|---|
| Random Forest Classifier ⭐ | 76.6% |
| Logistic Regression | 76.6% |
| Support Vector Machine (SVM) | 73.4% |

- **Train/Test Split:** 80% training / 20% testing (stratified)
- **Preprocessing:** StandardScaler normalisation
- **Key Finding:** Glucose is the strongest predictor (importance: 0.262), followed by BMI (0.163)

---

## Tech Stack

| Library | Purpose |
|---|---|
| `streamlit` | Web dashboard UI |
| `scikit-learn` | ML models, metrics, preprocessing |
| `pandas` / `numpy` | Data manipulation |
| `plotly` | Interactive charts |
| `pickle` | Model serialisation |

---

## Project Structure

```
diabetes-risk-assessment/
│
├── app.py                  # Main Streamlit application
├── model.pkl               # Trained Random Forest model
├── scaler.pkl              # Fitted StandardScaler
├── model_results.pkl       # Model comparison results + test data
├── README.md               # This file
└── requirements.txt        # Python dependencies
```

---

## Installation & Setup

### 1. Clone or download the project

```bash
git clone https://github.com/yourusername/diabetes-risk-assessment.git
cd diabetes-risk-assessment
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

---

## Requirements

Create a `requirements.txt` with the following:

```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
plotly>=5.18.0
```

---

## Clinical Disclaimer

This tool provides a **statistical risk estimate only** and is not a substitute for professional medical diagnosis. The model has a false negative rate of approximately 31% on the test set — meaning roughly 1 in 3 diabetic patients may be missed. Always consult a qualified healthcare provider for clinical decisions.

---

## Author

**Ajeet Singh**
B.Tech Computer Science & Engineering
CGC University, Mohali

> Built as part of an AI/ML course project exploring supervised learning and clinical decision support systems.

---

## Acknowledgements

- Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/diabetes) — Smith et al., 1988
- Built with [Streamlit](https://streamlit.io), [Scikit-learn](https://scikit-learn.org), and [Plotly](https://plotly.com)