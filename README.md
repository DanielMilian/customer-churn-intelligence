# Customer Churn Intelligence

A machine learning project that analyzes customer behavior, predicts customer churn, and provides an interactive dashboard for exploring churn patterns and individual customer risk.

The project uses the **IBM Telco Customer Churn dataset** and demonstrates an end-to-end machine learning workflow, from data preparation and exploratory analysis to model evaluation, explainability, automated testing, and Docker deployment.

## Project Overview

Customer churn is an important business problem for subscription-based companies. Identifying customers who are more likely to leave can help businesses investigate retention opportunities and make better-informed decisions.

This project aims to:

- Explore customer characteristics and churn patterns.
- Prepare and validate raw customer data.
- Train and compare classification models.
- Select a model using validation performance.
- Optimize the classification threshold.
- Explain model predictions using SHAP.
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

The analysis explores churn distribution and relationships between churn and customer characteristics, including contract type, tenure, and other service-related features.

### 3. Model training

Two classification algorithms are trained:

- Logistic Regression
- Random Forest

Both models use preprocessing pipelines containing numerical imputation and scaling, as well as categorical imputation and one-hot encoding.

Class weighting is used to account for the imbalance between churned and non-churned customers.

### 4. Validation and model selection

The dataset is divided using stratified sampling:

| Dataset | Proportion |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Final test | 20% |

The preprocessing pipeline is fitted using training data only.

The best model is selected using validation ROC-AUC. The final test set remains untouched during model selection.

### 5. Classification threshold optimization

The default classification threshold of 0.50 is not necessarily the most appropriate choice for identifying churn.

This project evaluates thresholds between 0.30 and 0.70 using validation data and selects the threshold with the highest validation F1-score.

The selected threshold is **0.60**, with a validation F1-score of approximately **0.6262**.

The selected threshold is saved in `models/best_threshold.json` and used by the prediction pipeline.

### 6. Final model evaluation

The selected model and threshold are evaluated on the held-out test set.

| Metric | Test result |
|---|---:|
| Accuracy | 0.77 |
| Precision | 0.54 |
| Recall | 0.71 |
| F1-score | 0.62 |
| ROC-AUC | 0.8428 |

The model identifies approximately 71% of customers who churned in the test set. Its precision indicates that some customers flagged as potential churners did not actually churn.

These results illustrate the trade-off between identifying more potential churners and generating false positive predictions.

### 7. Model explainability

The project uses:

- Permutation feature importance
- SHAP feature importance
- SHAP summary plots

These methods help identify which features influence model predictions. Feature importance describes predictive relationships and should not be interpreted as proof of causation.

## Interactive Dashboard

The Streamlit dashboard contains four sections:

1. **Overview** — customer and churn statistics.
2. **Customer Analytics** — churn patterns across customer groups.
3. **Model Performance** — evaluation metrics, confusion matrix, ROC curve, and explainability plots.
4. **Predict Churn** — enter customer characteristics and estimate churn probability.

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
python -m scripts.check_data
python -m scripts.prepare_data
python -m scripts.explore_data
```

### 5. Train and evaluate the models

```bash
python -m src.models.train
python -m src.models.evaluate
```

### 6. Run model explainability

```bash
python -m src.explainability.shap_analysis
```

### 7. Launch the dashboard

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

- Python
- Pandas
- NumPy
- Scikit-learn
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

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
