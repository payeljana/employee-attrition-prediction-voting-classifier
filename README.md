# Employee Attrition Prediction using Voting Classifier

> **Data Science Masterclass — Project 9**

Predicting employee attrition with **`VotingClassifier`**, comparing **Hard Voting**, **Uniform Soft Voting**, and **Weighted Soft Voting** over diverse estimators (`LogisticRegression`, `RandomForestClassifier`, calibrated `SVC`, and `GradientBoostingClassifier`).

## Dataset Overview
- **File:** `data/employee_attrition_voting.csv` (2,500 employees, 16 features)
- **Attrition Rate:** 24.84%

## Verified Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | 5-Fold CV Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.8400 | 0.7391 | 0.5484 | 0.6296 | 0.8726 | 0.8225 |
| **Voting_Soft_Weighted** | **0.8380** | **0.7590** | **0.5081** | **0.6087** | **0.8598** | **0.8195** |
| GradientBoosting | 0.8320 | 0.7222 | 0.5242 | 0.6075 | 0.8488 | 0.8135 |
| Voting_Soft_Uniform | 0.8340 | 0.7531 | 0.4919 | 0.5951 | 0.8600 | 0.8205 |
| Voting_Hard | 0.8280 | 0.7639 | 0.4435 | 0.5612 | — | 0.8210 |
| SVC_RBF (Calibrated) | 0.8180 | 0.7200 | 0.4355 | 0.5427 | 0.8346 | 0.8145 |
| RandomForest | 0.8140 | 0.7246 | 0.4032 | 0.5181 | 0.8429 | 0.8095 |

Soft voting weights: `LogisticRegression=1.5`, `RandomForest=1.5`, `SVC_RBF=1.0`, `GradientBoosting=2.5`.

## Visualizations

![Voting Classifier Comparison](outputs/voting_classifier_comparison.png)
![Voting Confusion Matrices](outputs/voting_confusion_matrices.png)

## Project Structure

```text
├── data/employee_attrition_voting.csv
├── notebooks/employee_attrition_voting_classifier.ipynb
├── outputs/
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
