# Customer Churn Intelligence

A machine learning project that analyzes customer behavior, predicts customer churn, and provides an interactive dashboard for exploring churn patterns and individual customer risk.

The project uses the **IBM Telco Customer Churn dataset** and demonstrates an end-to-end machine learning workflow, from data preparation and exploratory analysis to model benchmarking, hyperparameter optimization, explainability, automated testing, and Docker deployment.

## Project Overview

Customer churn is an important business problem for subscription-based companies. Identifying customers who are more likely to leave can help businesses investigate retention opportunities and make better-informed decisions.

This project aims to:

- Explore customer characteristics and churn patterns.
- Prepare and validate raw customer data.
- Train and compare multiple classification models.
- Select a model using validation performance.
- Optimize model hyperparameters using Optuna.
- Evaluate classification thresholds and their precision/recall trade-offs.
- Explain model predictions using SHAP and permutation importance.
- Provide an interactive Streamlit dashboard.
- Package the application using Docker.

## Dataset

**Source:** IBM Telco Customer Churn dataset.

The dataset contains 7,043 customer records and 21 original columns, including demographic information, subscribed services, contract details, monthly charges, and churn status.

The target variable is `Churn`:

- `Yes`: The customer churned.
- `No`: The customer stayed.

The raw and processed datasets are excluded from Git.

### Download the dataset

```bash
mkdir -p data/raw

curl -L --fail \
"https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" \
-o data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Machine Learning Workflow

### 1. Data preparation

- Load and validate the raw dataset.
- Clean column names and customer records.
- Handle missing and invalid values.
- Prepare numerical and categorical features.
- Separate the target variable from model inputs.

### 2. Exploratory Data Analysis

The analysis explores churn distribution and relationships between churn and customer characteristics, including contract type, tenure, monthly charges, and service subscriptions.

### 3. Model benchmarking

Five classification algorithms are trained and compared:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

The models use preprocessing pipelines containing numerical imputation and scaling, as well as categorical imputation and encoding.

Class weighting is used to account for the imbalance between churned and non-churned customers.

### 4. Validation and model selection

The dataset is divided using stratified sampling:

| Dataset | Proportion |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Final test | 20% |

The preprocessing pipeline is fitted using training data only.

Models are compared using validation performance. **CatBoost** was selected based on its validation ROC-AUC, with the strongest overall combination of ROC-AUC, PR-AUC, and F1-score among the benchmarked models.

The final test set is kept separate from model selection and hyperparameter optimization.

### 5. Hyperparameter optimization with Optuna

Optuna is used to optimize the three strongest models from the initial benchmark: CatBoost, XGBoost, and Logistic Regression.

Each model is optimized independently using 30 trials and five-fold stratified cross-validation.

The optimization objective is mean cross-validation ROC-AUC. The preprocessing pipeline is fitted independently within each fold to prevent data leakage.

The final validation split is kept separate from cross-validation and is used to compare the optimized candidates. The final test set is not used for hyperparameter optimization or model selection.

#### Cross-validation results

| Model | Mean CV ROC-AUC | CV standard deviation |
|---|---:|---:|
| CatBoost | **0.8514** | 0.0112 |
| XGBoost | 0.8512 | 0.0119 |
| Logistic Regression | 0.8481 | 0.0118 |

#### Tuned model comparison

All three candidates are evaluated on the same validation split at a classification threshold of 0.50.

| Model | Validation ROC-AUC | Validation PR-AUC | F1-score |
|---|---:|---:|---:|
| CatBoost | **0.8410** | **0.6530** | **0.6277** |
| XGBoost | 0.8401 | 0.6447 | 0.6165 |
| Logistic Regression | 0.8364 | 0.6436 | 0.6245 |

CatBoost remains the selected model, achieving the strongest validation ROC-AUC, PR-AUC, and F1-score among the optimized candidates.

Optimization parameters, trial histories, cross-validation summaries, and comparison results are saved in the `models/` and `reports/` directories.

### 6. Optimize model hyperparameters

Run the Optuna optimization scripts:

```bash
PYTHONPATH=. python -m src.models.tune_catboost
PYTHONPATH=. python -m src.models.tune_xgboost
PYTHONPATH=. python -m src.models.tune_logistic_regression
```

Compare the optimized candidates:

```bash
PYTHONPATH=. python -m src.models.compare_tuned_models
```

### 7. Final model evaluation

The promoted CatBoost model and selected threshold are evaluated on the held-out test set.

| Metric | Final test result |
|---|---:|
| Accuracy | 0.7807 |
| Precision | 0.5678 |
| Recall | 0.7273 |
| F1-score | 0.6377 |
| ROC-AUC | 0.8477 |
| PR-AUC | 0.6673 |

The model identifies approximately **72.7% of customers who churned** in the test set.

Its precision indicates that some customers flagged as potential churners did not actually churn.

These results illustrate the trade-off between identifying more potential churners and generating false positive predictions.

### 8. Model explainability

The project uses two complementary approaches:

- **Permutation feature importance:** Measures how model performance changes when individual features are shuffled.
- **SHAP (SHapley Additive exPlanations):** Estimates each feature's contribution to individual predictions and provides global feature importance and summary visualizations.

The analysis highlights important predictive features, including contract type, tenure, internet service, monthly charges, and online security.

Feature importance describes predictive relationships and should not be interpreted as proof of causation.

## Interactive Dashboard

## Dashboard Preview

The interactive Streamlit dashboard provides four main sections for exploring customer churn and model predictions.

### 1. Overview

Customer statistics, churn distribution, and key business insights.

![Dashboard Overview](reports/screenshots/customer_churn_Overview.png)

### 2. Customer Analytics

Exploration of churn patterns across customer characteristics, services, and contract types.

![Customer Analytics](reports/screenshots/customer_churn_Customer_Analytics.png)

### 3. Model Performance

Model evaluation metrics, confusion matrix, ROC curve, and SHAP explainability visualizations.

![Model Performance](reports/screenshots/customer_churn_Model_Performance.png)

### 4. Predict Churn

Enter customer information to obtain an estimated churn probability and risk classification.

![Predict Churn](reports/screenshots/customer_churn_Predict_Churn.png)

## Project Structure

```text
customer-churn-intelligence/
├── app/
│   └── dashboard.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── scripts/
│   ├── check_data.py
│   ├── prepare_data.py
│   └── explore_data.py
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   ├── explainability/
│   └── config.py
├── tests/
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Usage

### Requirements

- Python 3.12
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/DanielMilian/customer-churn-intelligence.git

cd customer-churn-intelligence
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and prepare the data

Download the dataset using the instructions above, then run:

```bash
PYTHONPATH=. python -m scripts.check_data
PYTHONPATH=. python -m scripts.prepare_data
PYTHONPATH=. python -m scripts.explore_data
```

### 5. Train and benchmark the models

```bash
PYTHONPATH=. python -m src.models.train
```

### 6. Optimize CatBoost hyperparameters

```bash
PYTHONPATH=. python -m src.models.tune_catboost
```

Compare the baseline and tuned CatBoost models:

```bash
PYTHONPATH=. python -m src.models.compare_catboost
```

### 7. Configure the promoted model

After reviewing validation results, promote the tuned candidate:

```bash
cp models/catboost_tuned_candidate.joblib models/best_model.joblib
```

Configure the selected validation threshold in `models/best_threshold.json`:

```json
{
    "threshold": 0.60
}
```

### 8. Run model explainability

```bash
PYTHONPATH=. python -m src.explainability.shap_analysis
```

### 9. Launch the dashboard

```bash
PYTHONPATH=. streamlit run app/dashboard.py
```

Open `http://localhost:8501` in your browser.

## Docker

The application can also run inside a Docker container.

Build the image:

```bash
docker build -t customer-churn-intelligence .
```

Run the container:

```bash
docker run --rm -p 8501:8501 \
  -v "$PWD/data/processed:/app/data/processed:ro" \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/reports/figures:/app/reports/figures:ro" \
  customer-churn-intelligence
```

Open `http://localhost:8501`.

The dataset, trained model, threshold configuration, and visualization files must first be generated locally. They are mounted into the container rather than copied into the Docker image.

## Automated Tests

The project includes automated tests for:

- Data cleaning
- Feature preparation
- Data validation
- Churn prediction

Run the test suite:

```bash
pytest -v
```

**Current result: 16 tests passed.**

## Technologies

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- XGBoost
- LightGBM
- Optuna
- Matplotlib
- Seaborn
- SHAP
- Streamlit
- Pytest
- Docker
- Git and GitHub

## Limitations

- Model performance depends on the available historical dataset.
- Predictions represent estimated churn probabilities, not certainty.
- Feature importance does not establish causal relationships.
- The model has not been validated on a separate company's customer data or in a live production environment.
- The trained model artifacts and datasets are excluded from Git and must be generated or supplied locally.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
