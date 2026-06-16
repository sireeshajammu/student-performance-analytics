# Student Performance Analytics

A learning analytics dashboard that predicts student engagement and performance risk using the Open University Learning Analytics Dataset (OULAD).

## Overview

Analyzes interaction logs from 32,000+ students across 22 course modules to identify at-risk students early in the semester. Combines feature engineering on VLE activity logs with ML classifiers and an interactive Plotly dashboard.

## Dataset

[OULAD](https://analyse.kmi.open.ac.uk/open_dataset) — Open University Learning Analytics Dataset
- 32,593 students, 22 module presentations
- Features: click logs, assessment scores, demographic data, final outcomes

## Tech Stack

- **ML**: scikit-learn (Random Forest, Logistic Regression, XGBoost)
- **Data**: pandas, NumPy
- **Visualization**: Plotly Dash, Matplotlib, Seaborn
- **NLP**: spaCy (for forum post analysis)

## Models

| Model | AUC-ROC | F1 (at-risk) |
|---|---|---|
| Logistic Regression | 0.74 | 0.68 |
| Random Forest | 0.81 | 0.76 |
| XGBoost | 0.83 | 0.79 |

## Features Engineered

- Total VLE clicks per week
- Assessment submission lag (days before deadline)
- Click velocity (rate of acceleration/deceleration)
- Interaction diversity (unique resource types accessed)
- Early warning index (composite score, weeks 1–3)

## Setup

```bash
pip install -r requirements.txt
# Download OULAD dataset and place in data/
python src/preprocess.py
python src/train.py
python dashboard/app.py
```


## Future Work

- Add LSTM model for time-series click prediction
- Deploy dashboard on Heroku
