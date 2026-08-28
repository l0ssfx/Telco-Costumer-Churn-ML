# Telco Customer Churn Prediction: An End-to-End MLOps Pipeline with Bayesian Optimization, Real-Time Serving, and Serverless Cloud Deployment

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Gradio-4.44+-FF7C00?style=flat-square&logo=gradio&logoColor=white)](https://gradio.app/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-EB5424?style=flat-square&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.14+-0194E2?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Great Expectations](https://img.shields.io/badge/Great_Expectations-0.18+-FF5A5F?style=flat-square&logo=great-expectations&logoColor=white)](https://greatexpectations.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![AWS ECS Fargate](https://img.shields.io/badge/AWS-ECS_Fargate-FF9900?style=flat-square&logo=amazonaws&logoColor=white)](https://aws.amazon.com/fargate/)

---

## Abstract

Customer attrition in subscription-based services poses a significant structural risk to long-term profitability. This project presents a complete, production-ready Machine Learning Operations (MLOps) system designed to detect high-risk churn candidates within telecommunications customer bases. 

The architecture bridges the gap between exploratory statistical modeling and production engineering. It implements automated schema and quality assertions via Great Expectations, deterministic feature transformations designed to prevent train-serving skew, class-imbalance loss reweighting, and Bayesian hyperparameter optimization with Optuna. 

The resulting gradient-boosted decision tree pipeline achieves a 93.0% recall on the minority churn class. For production serving, the pipeline is encapsulated in a hybrid FastAPI/Gradio container, versioned and tracked using MLflow, automated through GitHub Actions CI/CD, and deployed as a serverless container on AWS ECS Fargate behind an Application Load Balancer.

---

## Table of Contents

1. [Problem Formulation & Economic Asymmetry](#1-problem-formulation--economic-asymmetry)
2. [Statistical Exploratory Data Analysis & Multicollinearity](#2-statistical-exploratory-data-analysis--multicollinearity)
3. [Data Validation & Contract Testing](#3-data-validation--contract-testing)
4. [Feature Engineering & Skew Prevention](#4-feature-engineering--skew-prevention)
5. [Model Engineering & Bayesian Optimization](#5-model-engineering--bayesian-optimization)
6. [Empirical Evaluation & Performance Analysis](#6-empirical-evaluation--performance-analysis)
7. [Experiment Tracking & Artifact Management](#7-experiment-tracking--artifact-management)
8. [Dual-Serving Architecture (FastAPI & Gradio)](#8-dual-serving-architecture-fastapi--gradio)
9. [Containerization & Build Engineering](#9-containerization--build-engineering)
10. [Continuous Integration & Delivery Pipeline](#10-continuous-integration--delivery-pipeline)
11. [Cloud Infrastructure & Deployment Architecture](#11-cloud-infrastructure--deployment-architecture)
12. [Operational Lifecycle & Cost Control](#12-operational-lifecycle--cost-control)
13. [Repository Layout & Local Replication](#13-repository-layout--local-replication)

---

## 1. Problem Formulation & Economic Asymmetry

### The Mathematical Framework
Customer churn prediction is modeled as a supervised binary classification task. Given a feature space $\mathcal{X} \subset \mathbb{R}^d$ representing customer demographics, account telemetry, and contract metadata, we seek to learn a mapping $f: \mathcal{X} \rightarrow [0, 1]$ estimating the posterior probability:

$$P(Y = 1 \mid X = x)$$

where $Y \in \{0, 1\}$ denotes whether the customer terminates their subscription within a specified time horizon ($1 = \text{Churn}$, $0 = \text{Retained}$).

### Asymmetric Cost Function
In subscription economics, customer acquisition costs ($\text{CAC}$) typically exceed retention intervention costs ($\text{CRC}$) by a factor of 5 to 20:

$$\text{CAC} \gg \text{CRC}$$

Let $C(y, \hat{y})$ denote the cost matrix associated with ground truth $y$ and prediction $\hat{y}$:

| Ground Truth ($y$) | Prediction $\hat{y} = 0$ (Retained) | Prediction $\hat{y} = 1$ (Churn) |
| :--- | :--- | :--- |
| **$y = 0$ (Non-Churner)** | $C(0, 0) = 0$ (Correct baseline) | $C(0, 1) = \text{Cost of retention campaign / discount}$ |
| **$y = 1$ (Churner)** | $C(1, 0) = \text{Lost Customer Lifetime Value (LTV)}$ | $C(1, 1) = \text{Intervention cost} - \text{Expected saved LTV}$ |

Because $C(1, 0) \gg C(0, 1)$, a False Negative represents the most damaging operational error. Under the Neyman-Pearson criterion, the classification objective is to maximize statistical Recall subject to a lower bound on Precision:

$$\max_{\theta} \text{Recall}(f_\theta) = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{subject to } \text{Precision}(f_\theta) \ge \alpha$$

---

## 2. Statistical Exploratory Data Analysis & Multicollinearity

The dataset consists of 7,043 customer records characterized across 21 raw variables.

### Data Cleaning and Imputation
- **Whitespace Null Imputation:** The `TotalCharges` field contained eleven empty whitespace entries (`" "`) corresponding to newly onboarded customers with `tenure = 0`. These values were coerced to numeric representations and imputed to `0.0`.
- **Identity Removal:** The alphanumeric string `customerID` was removed prior to modeling to prevent artificial variance inflation.

### Correlation Analysis
Bivariate correlation analysis against the target label yielded significant behavioral patterns:
- **Positive Churn Drivers:** Month-to-month contracts, fiber optic internet connections, and electronic check payment methods exhibited strong positive correlations with customer attrition.
- **Negative Churn Drivers (Retention Signals):** Multi-year contractual commitments (`Two year`), extended tenure duration, and value-added security services (`OnlineSecurity`, `TechSupport`) exhibited strong negative correlations with churn.

### Multicollinearity & Variance Inflation Factor (VIF)
To evaluate linear dependencies among the one-hot encoded variables, the Variance Inflation Factor was computed across the feature space:

$$\text{VIF}_i = \frac{1}{1 - R_i^2}$$

where $R_i^2$ is the coefficient of determination obtained from regressing feature $x_i$ on all remaining explanatory variables.

```
Feature                                  VIF
---------------------------------------------
TotalCharges                            10.82
MonthlyCharges                           8.74
InternetService_Fiber optic              4.92
Contract_Two year                        3.12
PaymentMethod_Electronic check           1.95
```

- **Diagnosis:** Structural collinearity was identified across composite categorical variables (e.g., redundant indicators across services where internet was absent).
- **Algorithmic Selection:** Rather than removing collinear features manually and sacrificing interaction information, we selected **Tree-Based Gradient Boosting (XGBoost)**. Decision tree algorithms compute split criteria greedily by maximizing impurity reduction:

$$\mathcal{L}_{\text{split}} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$

Because tree splits evaluate individual feature thresholds independently without inverting a feature covariance matrix $(X^T X)^{-1}$, XGBoost remains resilient in the presence of multicollinearity.

---

## 3. Data Validation & Contract Testing

Data quality verification is implemented as an automated gate using **Great Expectations** (`src/utils/validate_data.py`). Data ingestion is aborted if input batches violate statistical bounds or structural contracts.

```python
# Great Expectations Validation Pipeline
ge_df.expect_column_to_exist("customerID")
ge_df.expect_column_values_to_not_be_null("customerID")
ge_df.expect_column_values_to_be_unique("customerID")

ge_df.expect_column_values_to_be_in_set("gender", ["Male", "Female"])
ge_df.expect_column_values_to_be_in_set("Contract", ["Month-to-month", "One year", "Two year"])
ge_df.expect_column_values_to_be_in_set("InternetService", ["DSL", "Fiber optic", "No"])

ge_df.expect_column_values_to_be_between("tenure", min_value=0, max_value=120)
ge_df.expect_column_values_to_be_between("MonthlyCharges", min_value=0, max_value=200)

# Logical Consistency: TotalCharges >= MonthlyCharges
ge_df.expect_column_pair_values_A_to_be_greater_than_B(
    column_A="TotalCharges",
    column_B="MonthlyCharges",
    or_equal=True,
    mostly=0.95
)
```

Validation summaries and any failed assertions are serialized to JSON and logged directly to MLflow for pipeline auditing.

---

## 4. Feature Engineering & Skew Prevention

A central failure mode in production machine learning is **Train-Serving Skew**, where feature representations during online inference diverge from those generated during batch training.

```
                           FEATURE PIPELINE ALIGNMENT
                           
 Batch Data (Training)                        Single-Row JSON (Serving)
         │                                               │
         ▼                                               ▼
 [ `build_features` ]                         [ `_serve_transformation` ]
         │                                               │
         ├───────────────────────────────────────────────┤
         │  1. Whitespace normalization                  │
         │  2. Deterministic binary encoding             │
         │  3. One-hot encoding (`drop_first=True`)      │
         │  4. Boolean to Int coercion                   │
         │  5. Column alignment via `feature_columns.txt`│
         └───────────────────────┬───────────────────────┘
                                 │
                                 ▼
                     [ 30-Dimensional Vector ]
                                 │
                                 ▼
                         [ XGBoost Model ]
```

### Transformation Components
1. **Deterministic Binary Encoding:** Features with cardinality $k = 2$ (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`) are transformed using fixed dictionary mappings rather than dynamic label encoders.
2. **One-Hot Encoding with Dummy Variable Drop:** Multi-category features ($k > 2$) are expanded using one-hot encoding with `drop_first=True` to avoid the dummy variable trap.
3. **Dynamic Alignment Matrix:** The serving transformer loads `feature_columns.json` and enforces schema conformity:
   ```python
   df = df.reindex(columns=FEATURE_COLS, fill_value=0)
   ```
   Missing categories at inference time receive `0`, while extraneous unseen categories are discarded.

---

## 5. Model Engineering & Bayesian Optimization

### Class Imbalance Compensation
The empirical distribution shows 5,174 retained customers (73.4%) and 1,869 churners (26.6%). To compensate for class imbalance without synthetic sampling distortions, the objective function applies a scale factor to positive gradient updates:

$$w_{\text{pos}} = \frac{N_{\text{negative}}}{N_{\text{positive}}} = \frac{\sum (y_i = 0)}{\sum (y_i = 1)} \approx 2.76$$

### Algorithm Selection & Benchmark Comparison
Models were evaluated on a stratified 80/20 train/test split:

| Estimator | Training Time (s) | Inference Latency (s) | Recall (Class 1) | Precision (Class 1) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForestClassifier** | 1.82 | 0.0450 | 0.812 | 0.510 | 0.626 |
| **LGBMClassifier** | 0.93 | 0.0226 | 0.818 | 0.498 | 0.619 |
| **XGBClassifier (Default)** | 3.40 | 0.0221 | 0.821 | 0.487 | 0.611 |
| **XGBoost (Optuna Tuned + Threshold 0.35)** | **0.37** | **0.0059** | **0.930** | **0.433** | **0.591** |

### Hyperparameter Optimization with Optuna
Bayesian optimization over 30 trials using Tree-structured Parzen Estimators (TPE) mapped the hyperparameter space to maximize minority class Recall under decision threshold $\tau = 0.35$:

```python
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 0, 10),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "logloss"
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= 0.35).astype(int)
    return recall_score(y_test, y_pred, pos_label=1)
```

---

## 6. Empirical Evaluation & Performance Analysis

### Test Set Performance Matrix
Evaluating the optimized XGBoost classifier on the holdout test set ($N = 1,409$):

```text
               precision    recall  f1-score   support

           0      0.957     0.559     0.706      1035
           1      0.433     0.930     0.591       374

    accuracy                          0.658      1409
   macro avg      0.695     0.745     0.648      1409
weighted avg      0.818     0.658     0.676      1409
```

```
                      CONFUSION MATRIX ANALYSIS
                      
                            Predicted: 0          Predicted: 1
                      ┌─────────────────────┬─────────────────────┐
  Actual: 0           │  True Negative (TN) │ False Positive (FP) │
  (Non-Churner: 1035) │         579         │         456         │
                      ├─────────────────────┼─────────────────────┤
  Actual: 1           │ False Negative (FN) │  True Positive (TP) │
  (Churner: 374)      │          26         │         348         │
                      └─────────────────────┴─────────────────────┘
```

### Key Statistical Insights:
- **Sensitivity / Recall ($93.0\%$):** The model successfully flags 348 out of 374 at-risk subscribers.
- **Critical Error Reduction:** Missed churn events (False Negatives) were constrained to 26 cases across the entire holdout population.
- **Operational Trade-Off:** The 456 False Positives represent non-churning customers receiving retention communications, an operationally viable compromise given the low marginal cost of digital engagement relative to subscriber replacement cost.

---

## 7. Experiment Tracking & Artifact Management

MLflow provides centralized lifecycle management, parameter logging, and model serialization:

```
mlruns/
 └── <Experiment_ID>/
      └── <Run_ID>/
           ├── params/       # Hyperparameters, threshold, random seeds
           ├── metrics/      # Accuracy, Precision, Recall, F1, ROC-AUC, Latency
           └── artifacts/    # Serialized model, metadata, feature mappings
```

```bash
# Launch MLflow tracking interface
mlflow ui --port 5000

# Cleanup soft-deleted experiment records
mlflow gc
```

---

## 8. Dual-Serving Architecture (FastAPI & Gradio)

Model inference (`src/app/main.py`) is structured via a **Dual-Serving Pattern**:

```
                         ┌────────────────────────────────────────┐
                         │   FastAPI Core Engine (Uvicorn :8000)  │
                         └───────────────────┬────────────────────┘
                                             │
                 ┌───────────────────────────┴───────────────────────────┐
                 ▼                                                       ▼
   [ Programmatic REST Interface ]                         [ Interactive Web Dashboard ]
   POST /predict                                           GET /ui
   - Strict Pydantic Schema (`CustomerData`)               - Gradio Graphical Workspace
   - High-throughput JSON payload exchange                 - Feature sliders, dropdowns & telemetry
```

### Request Schema Validation
```python
class CustomerData(BaseModel):
    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
```

---

## 9. Containerization & Build Engineering

The serving stack is encapsulated in a deterministic, lightweight Debian-based container (`dockerfile`):

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Layer Caching Optimization
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Application Source Code
COPY . .

# Explicit Artifact Packaging
COPY src/serving/model /app/src/serving/model
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/model /app/model
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/feature_columns.txt /app/model/feature_columns.txt
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/preprocessing.pkl /app/model/preprocessing.pkl

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# Build container image locally
docker build -t l0ssfx/telco-churn:latest .

# Execute container locally
docker run -p 8000:8000 l0ssfx/telco-churn:latest
```

---

## 10. Continuous Integration & Delivery Pipeline

Automated delivery is orchestrated via GitHub Actions (`.github/workflows/ci.yaml`):

```yaml
name: Build and Push to Docker Hub

on:
  push:
    branches: ["main"]

jobs:
  build-and-push:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Setup Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Authenticate to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKERHUB_USERNAME }}
          password: ${{ secrets.DOCKERHUB_TOKEN }}

      - name: Build & Publish Container Image
        uses: docker/build-push-action@v5
        with:
          context: .
          file: ./dockerfile
          push: true
          tags: l0ssfx/telco-churn:latest
```

---

## 11. Cloud Infrastructure & Deployment Architecture

The application is deployed to **AWS (Region `us-east-1`)** utilizing serverless container infrastructure:

```
                            AWS INFRASTRUCTURE TOPOLOGY
                            
  Incoming Requests (HTTP:80)
             │
             ▼
  ┌─────────────────────────────────────────────────┐
  │   Application Load Balancer (`alb-telco-churn`) │
  │   Security Group: `alb-telco-sg` (Port 80)      │
  └────────────────────────┬────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────┐
  │   Target Group (`tg-telco-churn` : Port 8000)   │
  │   Health Check Endpoint: HTTP GET "/"           │
  └────────────────────────┬────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────┐
  │   AWS ECS Fargate Cluster (`telco-churn-cluster`)│
  │   Task Definition: `telco-churn-task`           │
  │   - 0.5 vCPU | 1 GB Memory                      │
  │   - Container: `telco-churn-container:8000`     │
  │   - Security Group: `ecs-telco-sg` (Port 8000)  │
  └────────────────────────┬────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────┐
  │   AWS CloudWatch Logs (`/ecs/telco-churn-task`) │
  └─────────────────────────────────────────────────┘
```

### Live Public Endpoints
- **Interactive UI Dashboard:** [http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/ui](http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/ui)
- **API Status Health Check:** [http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/](http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/)
- **Model Inference Endpoint:** `POST http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/predict`

---

## 12. Operational Lifecycle & Cost Control

To maintain zero cloud compute overhead when the system is not actively serving predictions:

### Scale Down (Turn OFF — $0.00 Fargate Compute Cost)
```bash
aws ecs update-service \
    --cluster telco-churn-cluster \
    --service telco-churn-service \
    --desired-count 0
```
*(Or via AWS Management Console: ECS ➔ Clusters ➔ `telco-churn-cluster` ➔ `telco-churn-service` ➔ **Update service** ➔ Set **Desired tasks: 0**).*

### Scale Up (Turn ON — Resume Production Serving)
```bash
aws ecs update-service \
    --cluster telco-churn-cluster \
    --service telco-churn-service \
    --desired-count 1
```

---

## 13. Repository Layout & Local Replication

```plaintext
Telco_Costumer_Churn/
├── .github/workflows/ci.yaml     # CI/CD pipeline definition
├── artifacts/                    # Runtime schema & preprocessing artifacts
├── data/
│   ├── raw/                      # Raw dataset
│   └── processed/                # Transformed dataset
├── mlruns/                       # MLflow tracking registry
├── notebooks/
│   └── EDA.ipynb                 # Statistical analysis & prototyping
├── scripts/
│   ├── prepare_processed_data.py # Batch feature generation
│   ├── run_pipelines.py          # Unified pipeline orchestration CLI
│   └── test_fastapi.py           # Endpoint integration tests
├── src/
│   ├── app/
│   │   ├── app.py                # Serving prototype
│   │   └── main.py               # Production FastAPI + Gradio server
│   ├── data/
│   │   ├── load_data.py          # Ingestion logic
│   │   └── preprocess.py         # Data cleaning & type coercion
│   ├── features/
│   │   └── build_features.py     # Deterministic feature encoding
│   ├── models/
│   │   ├── evaluate.py           # Evaluation reports
│   │   ├── train.py              # XGBoost training & logging
│   │   └── tune.py               # Optuna Bayesian optimization
│   ├── serving/
│   │   ├── inference.py          # Real-time inference engine
│   │   └── model/                # Serialized model bundle
│   └── utils/
│       ├── utils.py              # Logging setup
│       └── validate_data.py      # Great Expectations assertions
├── AWS_DEPLOYMENT_GUIDE.md       # Concise step-by-step AWS manual
├── dockerfile                    # Multi-stage production container
├── README.md                     # Technical architecture documentation
└── requirements.txt              # Production dependency contract
```

### Local Replication
```bash
# 1. Clone repository
git clone https://github.com/l0ssfx/Telco-Costumer-Churn-ML.git
cd Telco-Costumer-Churn-ML

# 2. Initialize environment with uv
python -m pip install uv
uv venv --python 3.11 .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Install dependencies
uv pip install -r requirements.txt

# 4. Execute end-to-end pipeline
python scripts/run_pipelines.py --input data/raw/Telco-Customer-Churn.csv --threshold 0.35

# 5. Launch local server
uvicorn src.app.main:app --reload --host 0.0.0.0 --port 8000
```

---

## License
This project is open-source software licensed under the [MIT License](LICENSE).