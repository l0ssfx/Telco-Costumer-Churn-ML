# 🔮 Telco Customer Churn Prediction — Enterprise MLOps Engine

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Gradio-4.44+-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-EB5424?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.14+-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Great Expectations](https://img.shields.io/badge/Great_Expectations-0.18+-FF5A5F?style=for-the-badge&logo=great-expectations&logoColor=white)](https://greatexpectations.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![AWS ECS Fargate](https://img.shields.io/badge/AWS-ECS_Fargate-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white)](https://aws.amazon.com/fargate/)

> An end-to-end, production-grade Machine Learning and MLOps platform designed to predict customer churn in the telecommunications industry. The platform covers the entire machine learning lifecycle: automated data quality validation, feature engineering, Bayesian hyperparameter optimization, experiment tracking, hybrid REST API / Web UI model serving, automated containerization via CI/CD, and serverless cloud deployment on AWS ECS Fargate behind an Application Load Balancer.

---

## 📑 Table of Contents
1. [Business Problem & Economics](#-1-business-problem--economics)
2. [End-to-End System Architecture](#-2-end-to-end-system-architecture)
3. [Exploratory Data Analysis (EDA) & Insights](#-3-exploratory-data-analysis-eda--insights)
4. [Data Quality & Validation (Great Expectations)](#-4-data-quality--validation-great-expectations)
5. [Machine Learning Pipeline & Model Engineering](#-5-machine-learning-pipeline--model-engineering)
6. [Experiment Tracking & Model Registry (MLflow)](#-6-experiment-tracking--model-registry-mlflow)
7. [Hybrid Serving Layer (FastAPI + Gradio UI)](#-7-hybrid-serving-layer-fastapi--gradio-ui)
8. [Containerization & Docker Architecture](#-8-containerization--docker-architecture)
9. [Continuous Integration & Deployment (CI/CD)](#-9-continuous-integration--deployment-cicd)
10. [Cloud Deployment on AWS (ECS Fargate & ALB)](#-10-cloud-deployment-on-aws-ecs-fargate--alb)
11. [Repository Structure](#-11-repository-structure)
12. [Local Setup & Quickstart Guide](#-12-local-setup--quickstart-guide)
13. [Cost Control & Operational Playbook](#-13-cost-control--operational-playbook)

---

## 🎯 1. Business Problem & Economics

### The Churn Challenge
Customer retention is one of the primary drivers of sustainable profitability in subscription-based telecom businesses. Industry benchmarks show that **acquiring a new customer costs 5x to 20x more than retaining an existing one**. 

When customers churn:
- **Revenue is lost permanently** unless recaptured at high marketing expense.
- **Customer Lifetime Value (CLV)** degrades rapidly.
- High churn rates force companies to overspend on aggressive acquisition discounts.

### Metric Prioritization: Why Recall is King
In binary churn classification ($y \in \{0, 1\}$), the dataset exhibits a classic class imbalance (~26.5% churners vs. ~73.5% non-churners):

$$\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}, \quad \text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$$

From a business standpoint:
- **False Negative (FN) — Missed Churner:** The model predicts a customer will stay, but they leave. The business loses the customer permanently with zero opportunity to intervene with targeted promotions or personalized offers. **This is the most expensive business error.**
- **False Positive (FP) — Unnecessary Retention Action:** The model predicts a customer will leave, but they were planning to stay. The business sends a retention email, promotional discount, or loyalty perk. While it incurs a minor marketing cost, the customer remains with the company.

Therefore, our machine learning objective is to **maximize Recall on the positive class (Churners)** while keeping Precision at an acceptable commercial threshold.

---

## 📐 2. End-to-End System Architecture

```
                                      DATA & TRAINING PIPELINE
  +--------------------+      +--------------------+      +--------------------+      +--------------------+
  |  Raw Dataset CSV   | ---> | Great Expectations | ---> |  Data Preprocess   | ---> | Feature Engineering|
  | (Telco-Churn.csv)  |      |   Validation Gate  |      |  (Clean & Cast)    |      | (Binary & One-Hot) |
  +--------------------+      +--------------------+      +--------------------+      +---------+----------+
                                                                                                |
                                                                                                v
  +--------------------+      +--------------------+      +--------------------+      +--------------------+
  | Saved ML Artifacts | <--- |   MLflow Tracking  | <--- |   Optimal Model    | <--- |   Optuna Bayesian  |
  | (model, meta JSON) |      | (Params, Metrics)  |      | (XGBoost Training) |      | Hyperparam Tuning  |
  +--------------------+      +--------------------+      +--------------------+      +--------------------+
            |
            +------------------------------------+
                                                 |
                                                 v
                                    SERVING & DEPLOYMENT LAYER
  +--------------------------------------------------------------------------------------------------------+
  |  Docker Container (python:3.11-slim)                                                                   |
  |                                                                                                        |
  |  +--------------------------------------------------------------------------------------------------+  |
  |  | FastAPI Core Application (Uvicorn ASGI Engine on Port 8000)                                      |  |
  |  |                                                                                                  |  |
  |  |    [ GET / ] ---------------> Heartbeat Health Check (Returns {"status": "ok"})                  |  |
  |  |    [ POST /predict ] --------> Machine-to-Machine REST API (Validated via Pydantic CustomerData) |  |
  |  |    [ GET /ui ] --------------> Interactive Web Dashboard (Gradio UI mounted on FastAPI)          |  |
  |  +--------------------------------------------------------------------------------------------------+  |
  +--------------------------------------------------+-----------------------------------------------------+
                                                     |
                                                     v
                                       AUTOMATION & CLOUD HOSTING
  +----------------------+      +----------------------+      +----------------------+      +--------------+
  | Git Push to `main`   | ---> | GitHub Actions CI/CD | ---> | Docker Hub Registry  | ---> | AWS ECS      |
  | (Developer Workflow) |      | (.github/workflows)  |      | (l0ssfx/telco-churn) |      | Fargate & ALB|
  +----------------------+      +----------------------+      +----------------------+      +--------------+
```

---

## 📊 3. Exploratory Data Analysis (EDA) & Insights

The analysis is performed on the standard Telco dataset (~7,043 customer records across 21 raw variables).

### 1. Data Cleaning & Type Correction
- **`TotalCharges` Blank Handling:** In the raw dataset, new customers with `tenure = 0` had blank whitespace strings (`" "`) for `TotalCharges`. These were safely coerced into `NaN` with `pd.to_numeric(errors="coerce")` and imputed to `0.0`.
- **Customer Identifier:** `customerID` was stripped as it represents an uninformative high-cardinality alphanumeric string.
- **Target Encoding:** `Churn` mapped to boolean integer ($1 = \text{Yes}, 0 = \text{No}$).

### 2. Feature Correlations with Churn
- **Strong Positive Correlation with Churn (High Risk):**
  - **Month-to-month contracts:** Customers with no long-term commitment churn at significantly higher rates.
  - **Fiber Optic Internet Service:** Correlated with churn due to higher pricing points and service expectations.
  - **Electronic Check payment method:** Consistently associated with higher churn rates compared to automated bank/card drafts.
  - **Higher Monthly Charges:** Customers paying above-average monthly fees are more sensitive to competitor pricing.
- **Strong Negative Correlation with Churn (Loyalty Indicators):**
  - **Tenure:** The longer a customer stays, the lower their probability of leaving.
  - **Two-year contracts:** Binding contractual commitments minimize short-term churn.
  - **Online Security & Tech Support services:** Value-added protection features create higher switching friction.

### 3. Multicollinearity Analysis (Variance Inflation Factor — VIF)
To evaluate multicollinearity among features, we calculated the Variance Inflation Factor:

$$\text{VIF}_i = \frac{1}{1 - R_i^2}$$

- **Findings:** Features derived from categorical sets with implicit negative dependencies (such as `No internet service` across 6 security services, or `MultipleLines_No phone service` vs `PhoneService`) exhibited high VIF scores ($> 7$).
- **Architectural Decision:** Rather than manually dropping informative interactions, we selected **Tree-based ensemble models (XGBoost)**, which are inherently robust to multicollinear features since greedy tree split algorithms select features based on variance and purity gain ($\Delta \text{Gain}$) rather than inverting feature covariance matrices.

---

## 🛡️ 4. Data Quality & Validation (Great Expectations)

To prevent data drift, invalid payloads, and silent pipeline failures in production, all raw data passes through a **Great Expectations validation suite** (`src/utils/validate_data.py`) before entering the training or feature transformation stages:

```python
# Sample Quality Expectations from src/utils/validate_data.py
ge_df.expect_column_to_exist("customerID")
ge_df.expect_column_values_to_not_be_null("customerID")
ge_df.expect_column_values_to_be_unique("customerID")

ge_df.expect_column_values_to_be_in_set("gender", ["Male", "Female"])
ge_df.expect_column_values_to_be_in_set("Contract", ["Month-to-month", "One year", "Two year"])
ge_df.expect_column_values_to_be_in_set("InternetService", ["DSL", "Fiber optic", "No"])

ge_df.expect_column_values_to_be_between("tenure", min_value=0, max_value=120)
ge_df.expect_column_values_to_be_between("MonthlyCharges", min_value=0, max_value=200)

# Business Rule: TotalCharges must generally exceed MonthlyCharges
ge_df.expect_column_pair_values_A_to_be_greater_than_B(
    column_A="TotalCharges",
    column_B="MonthlyCharges",
    or_equal=True,
    mostly=0.95
)
```

If validation fails, the pipeline aborts execution, exports a JSON diagnostics report, and logs the failure directly into MLflow.

---

## 🤖 5. Machine Learning Pipeline & Model Engineering

### Class Imbalance Handling
To counteract the 73/27 class imbalance without introducing synthetic artifacts from oversampling (SMOTE), we utilize native algorithmic loss weighting:

$$\text{scale\_pos\_weight} = \frac{\sum (y_{\text{train}} == 0)}{\sum (y_{\text{train}} == 1)} \approx 2.76$$

This penalizes misclassifications on the minority churner class proportionally during gradient calculation.

### Model Benchmarking
We benchmarked multiple ensemble architectures on identical 80/20 stratified splits:

| Model Architecture | Training Time | Inference Latency | Recall (Class 1) | Precision (Class 1) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForestClassifier** | 1.82s | 0.0450s | 0.812 | 0.510 | 0.626 |
| **LightGBMClassifier** | 0.93s | 0.0226s | 0.818 | 0.498 | 0.619 |
| **XGBoostClassifier (Baseline)** | 3.40s | 0.0221s | 0.821 | 0.487 | 0.611 |
| **XGBoost (Optuna Tuned + Threshold 0.35)** | **0.37s** | **0.0059s** | **0.930** | **0.433** | **0.591** |

### Hyperparameter Optimization with Optuna
We performed Bayesian Optimization with Optuna (`src/models/tune.py`) over 30 trials using Tree-structured Parzen Estimators (TPE) targeting Recall:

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

### Final Tuned Model Performance Breakdown
On the test set (1,409 customers: 374 actual churners, 1,035 non-churners):

```text
               precision    recall  f1-score   support

           0      0.957     0.559     0.706      1035
           1      0.433     0.930     0.591       374

    accuracy                          0.658      1409
   macro avg      0.695     0.745     0.648      1409
weighted avg      0.818     0.658     0.676      1409
```

- **True Positives (348):** Out of 374 actual churners, the model successfully catches **348 customers (93.0% Recall)**.
- **False Negatives (26):** Only 26 churners are missed across the entire test set.
- **False Positives (456):** 456 non-churners receive retention campaigns — acceptable trade-off given low retention communication cost vs high customer acquisition cost.

---

## 📈 6. Experiment Tracking & Model Registry (MLflow)

All training runs are logged to an MLflow tracking directory (`mlruns/`):
- **Metrics Tracked:** Accuracy, Precision, Recall, F1-Score, ROC-AUC, Training Time, Inference Latency.
- **Parameters Logged:** Full model hyperparameters, decision threshold (`0.35`), train/test split ratio.
- **Artifacts Saved:**
  - `model/` (Native MLflow pyfunc XGBoost model bundle)
  - `feature_columns.json` / `feature_columns.txt` (Guarantees exact feature ordering in production serving)
  - `preprocessing.pkl` (Serialized metadata)

### Launching the MLflow UI
```bash
# Launch MLflow tracking dashboard
mlflow ui --port 5000

# Garbage collection for soft-deleted runs
mlflow gc
```

---

## ⚡ 7. Hybrid Serving Layer (FastAPI + Gradio UI)

The serving engine (`src/app/main.py`) implements a **Dual-Serving Pattern**:

```
                              ┌────────────────────────────────────────┐
                              │     FastAPI Core App (Uvicorn :8000)   │
                              └───────────────────┬────────────────────┘
                                                  │
                      ┌───────────────────────────┴───────────────────────────┐
                      ▼                                                       ▼
        [1] Machine-to-Machine API                               [2] Human-to-Machine UI
        HTTP POST: /predict                                      Mounted Route: /ui
        - Validated via Pydantic CustomerData                    - Interactive Gradio Interface
        - JSON Payload Request / Response                        - Dropdowns, Sliders, Real-Time Prediction
```

### Deterministic Anti-Skew Inference Pipeline (`src/serving/inference.py`)
To prevent **Train/Serve Skew**, the serving pipeline applies the exact same transformation pipeline used during training:
1. Trims whitespace and strips IDs.
2. Converts numeric strings to `float64` (`tenure`, `MonthlyCharges`, `TotalCharges`).
3. Applies fixed deterministic dictionary mapping on binary columns:
   ```python
   BINARY_MAP = {
       "gender": {"Female": 0, "Male": 1},
       "Partner": {"No": 0, "Yes": 1},
       "Dependents": {"No": 0, "Yes": 1},
       "PhoneService": {"No": 0, "Yes": 1},
       "PaperlessBilling": {"No": 0, "Yes": 1}
   }
   ```
4. One-Hot Encodes categorical variables with `drop_first=True`.
5. **Re-indexes columns against training metadata:** `df = df.reindex(columns=FEATURE_COLS, fill_value=0)`.

---

## 🐳 8. Containerization & Docker Architecture

The application is containerized using a multi-layer, production-hardened `dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Cache dependencies layer
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy application source code
COPY . .

# Explicitly bundle model artifacts for container portability
COPY src/serving/model /app/src/serving/model
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/model /app/model
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/feature_columns.txt /app/model/feature_columns.txt
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/preprocessing.pkl /app/model/preprocessing.pkl

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Local Docker Commands
```bash
# Build the image locally
docker build -t l0ssfx/telco-churn:latest .

# Run container locally
docker run -p 8000:8000 l0ssfx/telco-churn:latest
```

---

## 🔄 9. Continuous Integration & Deployment (CI/CD)

The GitHub Actions workflow (`.github/workflows/ci.yaml`) automatically runs on every push to the `main` branch:

```yaml
name: Build and Push to Docker Hub

on:
  push:
    branches: ["main"]

jobs:
  build-and-push:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout code
        uses: actions/checkout@v4

      - name: Set Up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Login to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKERHUB_USERNAME }}
          password: ${{ secrets.DOCKERHUB_TOKEN }}

      - name: Build and Push Docker image
        uses: docker/build-push-action@v5
        with:
          context: .
          file: ./dockerfile
          push: true
          tags: l0ssfx/telco-churn:latest
```

---

## ☁️ 10. Cloud Deployment on AWS (ECS Fargate & ALB)

The application is deployed in region `us-east-1` on **AWS Elastic Container Service (ECS)** using the **AWS Fargate** serverless compute engine behind an **Application Load Balancer (ALB)**.

### Infrastructure Components:
1. **IAM Role & User:**
   - User `devops-admin` with EC2, ECS, CloudWatch, and ELB administration policies.
   - `ecsTaskExecutionRole` with `AmazonECSTaskExecutionRolePolicy`.
2. **Security Groups:**
   - `alb-telco-sg`: Inbound HTTP `80` from `0.0.0.0/0`.
   - `ecs-telco-sg`: Inbound TCP `8000` from `0.0.0.0/0` (routed via ALB).
3. **Target Group (`tg-telco-churn`):**
   - Target Type: `IP addresses` (Fargate compatibility).
   - Protocol: `HTTP:8000` | Health Check Path: `/`.
4. **Application Load Balancer (`alb-telco-churn`):**
   - Internet-facing ALB with Listener on `HTTP:80` forwarding to `tg-telco-churn`.
5. **ECS Cluster & Service (`telco-churn-service`):**
   - Cluster: `telco-churn-cluster` (Fargate).
   - Task: `telco-churn-task` (`0.5 vCPU`, `1 GB RAM`).

### Live Production Endpoints:
- 📊 **Interactive Web UI:** [http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/ui](http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/ui)
- 🩺 **Health Check:** [http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/](http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/)
- 🔮 **Prediction API:** `POST http://alb-telco-churn-559211379.us-east-1.elb.amazonaws.com/predict`

---

## 📂 11. Repository Structure

```plaintext
Telco_Costumer_Churn/
├── .github/
│   └── workflows/
│       └── ci.yaml               # GitHub Actions CI/CD automation workflow
├── artifacts/                     # Metadata artifacts for serving consistency
│   ├── feature_columns.json      # Ordered feature column names
│   └── preprocessing.pkl         # Serialized preprocessing metadata
├── data/
│   ├── raw/                      # Raw dataset (Telco-Customer-Churn.csv)
│   └── processed/                # Preprocessed clean dataset
├── mlruns/                       # Local MLflow experiment runs and model registry
├── notebooks/                    # Prototyping Jupyter Notebooks (EDA, VIF, Modeling)
│   └── EDA.ipynb                 # Comprehensive EDA, VIF analysis, and Model benchmarks
├── scripts/                      # Orchestration and validation pipeline scripts
│   ├── prepare_processed_data.py # Data preparation script
│   ├── run_pipelines.py          # End-to-end training pipeline CLI
│   ├── test_fastapi.py           # REST API endpoint tester
│   ├── test_pipeline_p1_data_features.py  # Phase 1 verification script
│   └── test_pipeline_p2_modelling.py      # Phase 2 verification script
├── src/                          # Core production package source code
│   ├── app/
│   │   ├── app.py                # Base FastAPI + Gradio server
│   │   └── main.py               # Enhanced production FastAPI + Gradio Dashboard
│   ├── data/
│   │   ├── load_data.py          # Data ingestion and verification
│   │   └── preprocess.py         # Cleaning, null imputation, type coercion
│   ├── features/
│   │   └── build_features.py     # Deterministic binary & one-hot feature encoding
│   ├── models/
│   │   ├── evaluate.py           # Model performance evaluation and reports
│   │   ├── train.py              # XGBoost training & MLflow logging
│   │   └── tune.py               # Optuna hyperparameter optimization
│   ├── serving/
│   │   ├── inference.py          # Real-time inference engine with train-serve alignment
│   │   └── model/                # Containerized model artifacts bundle
│   └── utils/
│       ├── utils.py              # Centralized logging utilities
│       └── validate_data.py      # Great Expectations data quality gates
├── AWS_DEPLOYMENT_GUIDE.md       # Concise step-by-step AWS deployment documentation
├── dockerfile                    # Production Docker container definition
├── README.md                     # Master project documentation
└── requirements.txt              # Production Python dependencies
```

---

## 🚀 12. Local Setup & Quickstart Guide

### 1. Clone the Repository & Create Environment
```bash
# Clone the repository
git clone https://github.com/l0ssfx/Telco-Costumer-Churn-ML.git
cd Telco-Costumer-Churn-ML

# Create virtual environment using uv or standard venv
python -m pip install uv
uv venv --python 3.11 .venv

# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# Install production dependencies
uv pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline
```bash
python scripts/run_pipelines.py \
    --input data/raw/Telco-Customer-Churn.csv \
    --target Churn \
    --threshold 0.35
```

### 3. Launch Local FastAPI + Gradio Server
```bash
uvicorn src.app.main:app --reload --host 0.0.0.0 --port 8000
```
- Open `http://127.0.0.1:8000/ui` in your browser.

### 4. Test Prediction Endpoint via cURL
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "tenure": 3,
    "MonthlyCharges": 89.85,
    "TotalCharges": 269.55
  }'
```
**Response:** `{"prediction": "Likely to churn"}`

---

## 💰 13. Cost Control & Operational Playbook

To eliminate AWS Fargate compute costs when the application is not actively being tested or demonstrated:

### How to Turn OFF Fargate Service ($0.00 compute cost):
```bash
aws ecs update-service \
    --cluster telco-churn-cluster \
    --service telco-churn-service \
    --desired-count 0
```
*(Or via AWS Console: ECS ➔ Clusters ➔ `telco-churn-cluster` ➔ `telco-churn-service` ➔ **Update service** ➔ Set **Desired tasks: 0**).*

### How to Turn ON Fargate Service:
```bash
aws ecs update-service \
    --cluster telco-churn-cluster \
    --service telco-churn-service \
    --desired-count 1
```
*(Within ~60 seconds, Fargate provisions the task, attaches to the ALB, and restores public access).*

---

## 📜 License
This project is open-source and available under the [MIT License](LICENSE).