# Heart Disease Prediction

A Streamlit web application for predicting heart disease using a pre-trained **K-Nearest Neighbors (KNN)** classifier (`KNeighborsClassifier`) with `StandardScaler` feature scaling.

## Project Structure

- `app.py` — Streamlit web interface and prediction pipeline
- `KNN_heart.pkl` — Pre-trained `KNeighborsClassifier` model
- `scaler.pkl` — Fitted `StandardScaler` for input feature scaling
- `columns.pkl` — Expected feature column names and ordering after one-hot encoding
- `requirements.txt` — Python dependencies

## Input Features

The app accepts the following clinical inputs:

- **Age** (`18–100`)
- **Sex** (`M`, `F`)
- **Chest Pain Type** (`ATA`, `NAP`, `TA`, `ASY`)
- **Resting Blood Pressure** (`80–200` mm Hg)
- **Cholesterol** (`100–600` mg/dl)
- **Resting ECG** (`Normal`, `ST`, `LVH`)
- **Fasting Blood Sugar > 120 mg/dl** (`Yes`, `No`)
- **Max Heart Rate Achieved** (`60–220`)
- **Exercise Induced Angina** (`Y`, `N`)
- **Oldpeak (ST depression)** (`0.0–6.0`)
- **ST Slope** (`Up`, `Flat`, `Down`)

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/luckysingh708051-ai/Heart-Disease-Prediction.git
   cd Heart-Disease-Prediction
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Disclaimer

This application provides a machine-learning prediction and is **not** a substitute for professional medical diagnosis or advice.
