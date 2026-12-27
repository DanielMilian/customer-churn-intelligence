# Customer Churn Intelligence

An end-to-end machine learning project for predicting customer churn, identifying at-risk customers, and understanding customer behavior.

Built with Python and Scikit-learn using the IBM Telco Customer Churn dataset.

## Overview

The goal is to predict which customers are likely to leave a telecommunications service and identify the factors associated with churn.

The project includes:
- Data cleaning and preprocessing
- Exploratory data analysis
- Machine learning model training
- Model evaluation and comparison
- Feature importance analysis

## Dataset

**Source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)

- 7,043 customers
- 21 columns
- Target variable: `Churn`
- 1,869 customers churned

## Tech Stack

- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Model Results

Two classification models were evaluated using a stratified 80/20 train/test split.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | 75.30% |
| Precision | 50.43% | 52.61% |
| Recall | **78.34%** | 70.05% |
| F1-score | **61.36%** | 60.09% |
| ROC-AUC | **84.16%** | 83.32% |

**Best baseline model: Logistic Regression**

It achieved the highest ROC-AUC and recall, making it a promising starting point for identifying customers at risk of churn.

## Key Findings

Permutation importance identified the following influential features:

1. Tenure
2. Internet Service
3. Monthly Charges
4. Contract
5. Total Charges

Tenure was the strongest predictor according to the current model's permutation importance.

## Visualizations

### Churn Distribution
![Churn Distribution](reports/figures/churn_distribution.png)

### Churn by Contract
![Churn by Contract](reports/figures/churn_by_contract.png)

### Model Evaluation
![Confusion Matrix](reports/figures/confusion_matrix.png)

![ROC Curve](reports/figures/roc_curve.png)

## Installation

Clone the repository:

```bash
git clone git@github.com:DanielMilian/customer-churn-intelligence.git
cd customer-churn-intelligence
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset:

```bash
mkdir -p data/raw

curl -L --fail \
"https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" \
-o data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Run the pipeline steps:

```bash
python -m scripts.check_data
python -m scripts.prepare_data
python -m scripts.explore_data
python -m src.models.train
python -m src.models.evaluate
python -m src.explainability.shap_analysis
```

## Author

**Daniel Milian** · [GitHub](https://github.com/DanielMilian)

## License

MIT
