# Credit Risk Prediction with Explainability

A machine-learning project that predicts whether a loan applicant is likely to default, estimates the probability of default, applies a calibrated classification threshold, and exposes the result through a FastAPI service and a browser-based frontend.

## Project Overview

Credit default prediction helps lenders identify high-risk applicants before approving a loan. This project uses applicant demographics, financial information, loan details, and credit-history attributes to produce a default probability and a low-risk or high-risk classification.

The project includes:

- Exploratory data analysis and data cleaning in a Jupyter notebook.
- Baseline Logistic Regression and tuned XGBoost models.
- Stratified cross-validation, test-set evaluation, probability calibration, and threshold optimization.
- Global and local SHAP explanations.
- A persisted calibrated model and optimized decision threshold.
- A FastAPI backend with Swagger documentation and a static HTML/CSS/JavaScript frontend.
- Render deployment configuration.

## Features

- Predicts binary loan default (`0` = no default, `1` = default).
- Returns the calibrated default probability, selected threshold, binary prediction, and result label.
- Compares Logistic Regression and XGBoost using cross-validation and held-out test data.
- Uses median or constant imputation, standardization for Logistic Regression, and one-hot encoding for categorical variables through scikit-learn pipelines.
- Applies class weighting and `scale_pos_weight` to account for the minority default class.
- Tunes XGBoost hyperparameters with `RandomizedSearchCV` and five-fold stratified cross-validation.
- Calibrates the selected XGBoost model with sigmoid calibration.
- Optimizes the decision threshold using precision, recall, and F1 score.
- Generates SHAP summary and waterfall plots for global and local explainability.
- Serves the frontend and prediction API from the same FastAPI application.

## Dataset

The repository includes `credit_risk_dataset.csv`. The notebook loads this file directly and does not contain an embedded dataset-source URL or attribution, so the original external source cannot be verified from the repository alone.

The raw dataset contains 32,581 rows and 12 columns:

- 25,473 records labeled `0` (non-default).
- 7,108 records labeled `1` (default).
- 4,011 missing values overall.
- 165 duplicate rows.

| Feature | Type | Description | Missing values |
|---|---|---|---:|
| `person_age` | Numeric | Applicant age | 0 |
| `person_income` | Numeric | Applicant annual income | 0 |
| `person_home_ownership` | Categorical | Rent, mortgage, own, or other | 0 |
| `person_emp_length` | Numeric | Employment length in years | 895 |
| `loan_intent` | Categorical | Purpose of the loan | 0 |
| `loan_grade` | Categorical | Assigned loan grade | 0 |
| `loan_amnt` | Numeric | Loan amount | 0 |
| `loan_int_rate` | Numeric | Loan interest rate | 3,116 |
| `loan_percent_income` | Numeric | Loan amount as a proportion of income | 0 |
| `cb_person_default_on_file` | Categorical | Whether a prior default is recorded | 0 |
| `cb_person_cred_hist_length` | Numeric | Length of credit history | 0 |
| `loan_status` | Binary target | `1` indicates default; `0` indicates no default | 0 |

Notable raw-data ranges include applicant age from 20 to 144 and employment length from 0 to 123 years. The notebook applies validation rules to remove implausible ages and employment lengths.

## ML Workflow

### 1. Data loading and exploratory analysis

The notebook loads the CSV with Pandas and examines shape, data types, missing values, target distribution, outliers, correlations, and class balance.

### 2. Data cleaning

The cleaning step:

- Removes duplicate rows.
- Keeps applicants aged 18 through 100.
- Removes employment lengths greater than age or 60.
- Removes loan amounts that are not positive.
- Checks the observed interest-rate range of 5.42% to 23.22%.

The cleaning output in the executed notebook contains 31,522 rows after the complete filtering sequence.

### 3. Split and preprocessing

The data is split into 80% training and 20% testing data with `random_state=42` and stratification:

- Training rows: 25,217.
- Test rows: 6,305.

Numeric features:

- `person_age`
- `person_income`
- `person_emp_length`
- `loan_amnt`
- `loan_int_rate`
- `loan_percent_income`
- `cb_person_cred_hist_length`

Categorical features:

- `person_home_ownership`
- `loan_intent`
- `loan_grade`
- `cb_person_default_on_file`

For Logistic Regression, numeric values receive median imputation and standard scaling. Categorical values receive constant imputation and one-hot encoding. For XGBoost, numeric values receive median imputation and categorical values receive constant imputation and one-hot encoding without scaling.

### 4. Baseline and XGBoost models

The baseline is Logistic Regression with balanced class weights. A separate XGBoost pipeline uses `scale_pos_weight`, which is calculated as negative-to-positive training class counts.

Five-fold stratified cross-validation is used to evaluate:

- ROC-AUC
- Accuracy
- Precision
- Recall
- F1

`RandomizedSearchCV` tests 150 XGBoost parameter combinations across 750 five-fold fits using average precision as the optimization metric.

The best recorded parameters are:

| Parameter | Best value |
|---|---:|
| `n_estimators` | 329 |
| `max_depth` | 6 |
| `learning_rate` | 0.12196638347217718 |
| `subsample` | 0.9761748520210528 |
| `colsample_bytree` | 0.7461674095087713 |
| `min_child_weight` | 4 |
| `gamma` | 0.6341458237069991 |

## Model Evaluation

### Five-fold cross-validation

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.87051 | 0.81159 | 0.54482 | 0.77815 | 0.64080 |
| XGBoost | 0.93938 | 0.90867 | 0.79134 | 0.78567 | 0.78803 |

### Held-out test comparison

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.82 | 0.56 | 0.79 | 0.65 |
| Tuned XGBoost | 0.92 | 0.83 | 0.81 | 0.82 |

The tuned XGBoost model outperformed Logistic Regression on the comparison metrics recorded in the notebook.

A threshold-search experiment using the uncalibrated XGBoost probabilities reported:

- Selected threshold: approximately `0.76`.
- Accuracy: `0.94`.
- Precision: `0.98`.
- Recall: `0.73`.
- F1: `0.83`.

The final deployed threshold is calculated from the calibrated model instead. Reproducing the calibrated probability evaluation on the held-out test set produced:

- Threshold: `0.7860637692901806`.
- Accuracy: `0.94036`.
- Precision: `0.98428`.
- Recall: `0.73568`.
- F1: `0.84202`.
- ROC-AUC: `0.95390`.
- Average precision: `0.91237`.

The calibrated-model confusion matrix was:

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 4,927 | 16 |
| Actual 1 | 360 | 1,002 |

The notebook's separate default-prediction analysis recorded 223 false positives and 263 false negatives for the tuned model's default threshold behavior. These counts are distinct from the final calibrated-threshold confusion matrix above.

## Calibration and Threshold Optimization

The notebook trains `CalibratedClassifierCV` with sigmoid/Platt scaling around the tuned XGBoost pipeline using five folds. Calibration makes the returned probabilities more suitable for probability interpretation than the raw model scores alone.

The final threshold workflow:

1. Obtain calibrated default probabilities for `X_test`.
2. Generate precision-recall pairs with `precision_recall_curve`.
3. Compute F1 for each threshold:

   `F1 = 2 × precision × recall / (precision + recall + epsilon)`

4. Select the threshold maximizing F1.
5. Save the threshold to `best_threshold.pkl`.
6. Save the calibrated model to `credit_risk_model.pkl`.

The final saved threshold is `0.7860637692901806`. At prediction time, FastAPI compares `probability >= threshold` to assign a binary result.

## SHAP Explainability

The notebook uses SHAP's `TreeExplainer` with the trained XGBoost classifier and transformed test data.

It implements:

- A SHAP summary plot for global feature importance and the direction of feature effects.
- A SHAP waterfall plot for local explanation of a selected applicant.
- A SHAP values array for all transformed test rows.

The current FastAPI and frontend return only probability, threshold, binary class, and result label. They do not expose SHAP values or textual feature explanations to API callers.

## System Architecture

```mermaid
flowchart LR
    U[Applicant] --> F[Static HTML/CSS/JavaScript Frontend]
    F -->|POST /predict with JSON| A[FastAPI Application]
    A --> V[Pydantic LoanApplication Validation]
    V --> P[Pandas DataFrame]
    P --> L[Loaded Preprocessing Pipeline]
    L --> C[CalibratedClassifierCV XGBoost Model]
    C --> Q[Default Probability]
    T[best_threshold.pkl] --> D
    Q --> D{Probability >= Threshold}
    D -->|Yes| HR[High Risk]
    D -->|No| LR[Low Risk]
    HR --> R[JSON Prediction Response]
    LR --> R
    R --> F
    M[credit_risk_model.pkl] --> C
```

The static frontend is mounted at `/`. FastAPI loads both serialized artifacts during application lifespan startup and clears them at shutdown.

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Data analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Gradient boosting | XGBoost |
| Explainability | SHAP |
| API | FastAPI, Uvicorn |
| Validation | Pydantic |
| Serialization | Joblib |
| Frontend | HTML, CSS, JavaScript |
| Deployment configuration | Render Blueprint YAML |

The notebook uses SHAP, although SHAP is not currently listed in `requirements.txt`. Add a compatible SHAP package line before using notebook-only or reproducible notebook deployment workflows on a fresh environment.

## Project Structure

```text
credit-risk/
├── .gitignore
├── main.py                    # FastAPI application and prediction endpoint
├── Credit_Risk.ipynb          # EDA, training, tuning, calibration, SHAP, saving
├── credit_risk_dataset.csv    # Source dataset
├── credit_risk_model.pkl      # Serialized calibrated classifier
├── best_threshold.pkl         # Serialized F1-selected threshold
├── requirements.txt           # Python dependencies
├── runtime.txt                # Python runtime declaration
├── render.yaml                # Render web-service configuration
├── static/
│   ├── index.html             # Applicant assessment interface
│   ├── script.js              # API request and result rendering
│   └── style.css              # Frontend styling
└── README.md
```

The local `venv/` directory is ignored and should not be committed. The `.vscode/` configuration is not required for application execution.

## Installation and Setup

### 1. Install uv

Use an existing uv installation or install it according to your platform's uv setup instructions.

### 2. Create a virtual environment

From the repository root:

```powershell
uv venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
uv pip install -r requirements.txt
```

The runtime file records Python `3.12.4`. The trained model should remain compatible with the versions used to create it: the project requirements currently pin Scikit-learn `1.6.1`, XGBoost `3.4.1`, and Pandas `2.2.2`.

SHAP is used by the notebook but is not currently included in `requirements.txt`. To reproduce notebook explainability in a clean environment, install it separately:

```powershell
uv pip install shap
```

## Running the Application

### Backend

Start FastAPI from the repository root:

```powershell
uv run uvicorn main:app --reload
```

If `uv run` resolves dependencies differently for your setup, run the environment's Uvicorn module directly:

```powershell
.venv\Scripts\python.exe -m uvicorn main:app --reload
```

The application listens on `http://127.0.0.1:8000` by default.

- Frontend: `http://127.0.0.1:8000/`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

The FastAPI static mount serves the frontend directly, so no separate frontend server is required.

## API Usage

### `GET /`

Serves `static/index.html`.

### `GET /docs`

Serves Swagger UI.

### `POST /predict`

Accepts all 11 visible input fields and returns the probability, threshold, binary result, and human-readable label.

Sample request:

```json
{
  "person_age": 30,
  "person_income": 600000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 100000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

PowerShell example:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" -ContentType "application/json" -Body '{
  "person_age": 30,
  "person_income": 600000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 100000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}'
```

Example response for the model smoke test:

```json
{
  "default_probability": 0.0237312465837685,
  "default_prediction": 0,
  "threshold": 0.7860637692901806,
  "Result": "Low Risk"
}
```

Actual values depend on the submitted applicant fields and the currently loaded serialized model.

## Deployment

`render.yaml` defines a Python web service named `credit-ledger` with:

- Free plan.
- `pip install -r requirements.txt` build command.
- Uvicorn start command binding to `0.0.0.0` on the platform-provided port.
- Automatic deployment enabled.

Both `credit_risk_model.pkl` and `best_threshold.pkl` must be present in the repository or available to the deployed service. The virtual environment and Python cache are excluded through `.gitignore`.

## Results and Future Improvements

### Findings

- XGBoost achieved stronger five-fold and held-out test results than the Logistic Regression baseline.
- The tuned XGBoost model reached `0.93938` mean cross-validation ROC-AUC and `0.78803` mean cross-validation F1.
- In held-out test comparison, tuned XGBoost reached `0.92` accuracy and `0.82` F1 compared with `0.82` accuracy and `0.65` F1 for Logistic Regression.
- Sigmoid calibration and an F1-optimized threshold produced `0.94036` accuracy and `0.84202` F1 on the calibrated held-out reproduction.
- The calibrated threshold resulted in 4,927 true negatives, 16 false positives, 360 false negatives, and 1,002 true positives on the test set in that reproduction.
- SHAP plots provide notebook-level global and local interpretation; the API is not exposing SHAP explanations yet.

### Limitations

- The notebook evaluates threshold selection on test data, so the threshold is not derived using a separate validation set.
- The frontend is a compact assessment interface rather than a formal lending decision system.
- The repository does not document the original external dataset source or a formal data license.
- The model is trained on a historical dataset and may not generalize to another institution or population.
- Some credit-risk decisions require fairness, bias, and regulatory analysis that this project does not include.
- SHAP is used in the notebook but is not declared in `requirements.txt`.
- Deployment safety and environment compatibility depend on matching the model and dependency versions.

### Future Improvements

- Move threshold selection to cross-validation or a dedicated validation set.
- Preserve a separate holdout test set for final unbiased reporting.
- Add fairness and subgroup-performance analysis.
- Add unit and integration tests for preprocessing, model loading, and API responses.
- Add SHAP output to the API or frontend.
- Add monitoring for prediction drift and probability calibration drift.
- Add explicit schema examples and API error handling.
- Document and verify the original dataset source and license.
- Add SHAP to `requirements.txt` for complete environment reproducibility.
