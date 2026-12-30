# Credit Card Fraud Detection with XGBoost

An end-to-end machine learning project that flags suspicious card transactions, explains why, and serves predictions through a REST API.

**Author:** Meraol Alemayehu

## Overview
Fraud is rare (about 1% of transactions), so accuracy alone is misleading. This project focuses on precision, recall and the business cost of each decision.

## Features
- 27 behavioural features such as spending velocity, travel speed and new-device detection
- Time-ordered data split, with features built only from past transactions
- XGBoost tuned with Optuna and early stopping
- Probability calibration and a cost-based decision threshold
- SHAP-based explanations for risk factors
- FastAPI service, tests and Dockerfile

## Results
Test period: 30,265 transactions, 252 of them fraud.

| Metric | Score |
|---|---|
| Precision | 0.865 |
| Recall | 0.992 |
| F1 | 0.924 |
| PR-AUC | 0.994 |
| ROC-AUC | 0.999 |

![Precision-Recall curve](reports/pr_curve.png)
![Feature importance](reports/shap_importance.png)

> **Note:** The data is synthetic. These scores are much higher than you should expect on real transactions.

## Tech Stack
Python, XGBoost, Optuna, scikit-learn, pandas, FastAPI, pytest, Docker

## Getting Started
```bash
pip install -r requirements.txt
python -m fraud.train --trials 25    # train the model
python demo.py                       # try two example transactions
python -m pytest -q                  # run tests
uvicorn api.main:app --reload        # start the API
```
main API docs: http://127.0.0.1:8000/docs

## Project Structure
```
fraud/      data generation, features, training, scoring
api/        REST API
tests/      automated tests
data/       synthetic transactions
models/     trained model files
reports/    metrics and charts
```

## Limitations and Future Work
- Validate on a real public dataset
- Move card history from memory to a shared store such as Redis
- Add API authentication
- Monitor for changes in fraud patterns over time