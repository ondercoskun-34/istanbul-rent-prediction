# Istanbul Rental Price Prediction

## Project Overview

A machine learning application that predicts monthly rental prices in Istanbul using XGBoost and Streamlit.

## Dataset

- 39 districts of Istanbul
- 6,518 processed rental listings
- 5,214 training samples
- 1,304 test samples

## Input Features

- District
- Neighborhood
- Number of rooms
- Property size (m²)
- Floor

## Model Performance

| Metric | Result |
|---|---:|
| R² Score | 0.7620 |
| RMSE | 22,072.33 TL |

## Technologies

- Python
- Pandas
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Limitations

Predictions are based on advertised rental prices and may differ from actual rental agreements. Preprocessing before data splitting is also a limitation of the model evaluation.

## Author

Önder Coşkun