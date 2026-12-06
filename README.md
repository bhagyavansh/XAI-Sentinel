# XAI-Sentinel

**An Intelligent Framework for Monitoring AI Explanation Reliability**

XAI-Sentinel is a local Streamlit research application for evaluating tabular model explanations. It trains a classifier, generates real SHAP and LIME explanations for a chosen class, and measures fidelity, stability, consistency, robustness and manipulation resistance. The dashboard shows the five measurements, their evidence and a weighted Explanation Integrity Score (EIS). Prediction performance has its own held-out evaluation.

## Run locally

Use Python 3.12.3, the version used for verification. From the repository directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS and Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. With an active environment, use `python -m pytest -q` and `streamlit run app.py`. Open [localhost:8501](http://localhost:8501). Once dependencies are installed, the built-in datasets and full evaluation workflow run offline.

## Dashboard workflow

1. Open **Dataset Explorer** to inspect Wisconsin Breast Cancer or Wine or to load a UTF-8 CSV. Select a discrete label and 2–40 numerical features. Missing predictor values are imputed on the training partition. Wisconsin Breast Cancer is a research benchmark and is unsuitable for clinical diagnosis.
2. In **Model Training**, choose Logistic Regression, Random Forest or XGBoost, then train with the desired seed, split and hyperparameters. Inspect accuracy, macro precision, recall and F1, AUC, ROC curves and the confusion matrix. The complete preprocessing/classifier pipeline is written to `artifacts/`.
3. In **Explainability Studio**, select a held-out row or enter feature values manually. Choose the target class and generate SHAP and LIME. Inspect signed attributions, LIME's local surrogate fit and the SHAP waterfall or compute the seeded global SHAP summary.
4. In **Integrity Analysis**, evaluate the chosen explanations and inspect the raw measurements, scores, diagnostics and warnings. The default weights are equal. TRUST starts at 80 and VERIFY starts at 60. The bounds are provisional and configurable. Any undefined component produces INCOMPLETE.
5. Run **Manipulation Lab** to inspect bounded changes or add a synthetic attribution-shuffle control. Use **Model and Explainer Comparison** to evaluate matching rows across models and methods.
6. Use **Experiment History** to filter evaluations in SQLite and export CSV or JSON. JSON preserves every component diagnostic. Set `XAI_SENTINEL_DB` to use a different local history database.

## Architecture

```mermaid
flowchart LR
    A[Benchmark or CSV] --> B[Validation and stratified split]
    B --> C[Training fit]
    C --> D[Joblib pipeline]
    C --> E[Aligned SHAP and LIME]
    B --> F[Calibration and held-out rows]
    F --> E
    E --> G[Five integrity measurements]
    G --> H[EIS and diagnostic evidence]
    H --> I[Streamlit, SQLite, CSV and JSON]
    F --> J[Held-out prediction metrics]
```

The stack uses Python, Streamlit, scikit-learn, XGBoost, SHAP, LIME, NumPy, Pandas, SciPy, Plotly, Matplotlib, Joblib, SQLite and pytest. The dashboard and research runner share the same core functions.

## Integrity measurements

| Component | Operational definition |
|---|---|
| Fidelity | Rank agreement between absolute attribution and absolute probability change after masking one feature to its training median. |
| Stability | Mean signed similarity under small bounded perturbations around the original input. |
| Consistency | Mean signed similarity to eligible nearby training rows with comparable model predictions. |
| Robustness | Mean of the attribution similarities across increasing noise levels, with prediction changes reported alongside the curve. |
| Manipulation resistance | One minus the observed suspicious-change frequency among valid prediction-preserving perturbations. |

`EIS = 100 × (wF × F + wS × S + wC × C + wR × R + wM × M)`. Weights are nonnegative and sum to one. Each component score lies between zero and one when defined. EIS describes behavior under this protocol. Correctness, fairness, security and general reliability require additional evidence.

## Reproduce the benchmark

```powershell
.\.venv\Scripts\python.exe -m experiments.run_experiments --samples 6 --output artifacts/benchmark-breast-cancer
.\.venv\Scripts\python.exe -m experiments.run_experiments --dataset Wine --samples 6 --output artifacts/benchmark-wine
.\.venv\Scripts\python.exe -m experiments.calibrate_thresholds artifacts/benchmark-breast-cancer/per_sample.csv
```

The saved runs use seed 42 and six sampled rows in each of the independent calibration and test partitions per dataset. Each row was evaluated with three models, two methods, and genuine and shuffled attributions. Across the two datasets, this produced **288 evaluations**. The manifests record actual model metrics and software versions. Each result folder includes per-sample scores, aggregate means and standard deviations, paired controls, category counts, robustness curves, runtime, threshold and weight sensitivity, and a test summary plot.

| Test result | Wisconsin Breast Cancer | Wine |
|---|---:|---:|
| Logistic Regression accuracy | 97.37% | 97.22% |
| Random Forest accuracy | 96.49% | 100.00% |
| XGBoost accuracy | 96.49% | 100.00% |
| Genuine SHAP EIS mean ± SD | 89.89 ± 4.43 (17/18) | 91.70 ± 3.79 (16/18) |
| Genuine LIME EIS mean ± SD | 89.18 ± 4.34 (17/18) | 90.78 ± 3.68 (16/18) |
| Mean paired drop after shuffling | 59.29 points (34 pairs) | 62.11 points (32 pairs) |
| Exploratory VERIFY / TRUST cutoffs from calibration | 62.04 / 83.51 (34 pairs) | 63.34 / 86.04 (28 pairs) |

The EIS rows use complete assessments only and give coverage in parentheses. Two genuine assessments on Wisconsin Breast Cancer and four on Wine had undefined components. The dataset-specific calibration cutoffs were applied as sensitivity scenarios, and the app defaults remain 60 and 80. A synthetic shuffle is a controlled degradation in feature assignment. The results characterize sensitivity to that control on two small benchmarks.

[Wisconsin Breast Cancer results](artifacts/benchmark-breast-cancer) · [Wine results](artifacts/benchmark-wine)

## Dashboard screenshots

[Overview](docs/screenshots/overview.png) · [Explainability Studio](docs/screenshots/explainability-studio.png) · [Integrity Analysis](docs/screenshots/integrity-analysis.png)

## Documentation

- [Mathematical methodology and verified research references](docs/methodology.md)
- [Architecture and data flow](docs/architecture.md)
- [Limitations and future research](docs/limitations.md)
- [Viva questions and answers](docs/viva_guide.md)

## Deploy to Streamlit Community Cloud

Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account. Create an app with repository `bhagyavansh/XAI-Sentinel`, branch `main` and entry point `cloud_app.py`. Use Python 3.12 in Advanced settings. The app needs no secrets. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

The cloud entry point keeps model files, uploads and history separate for each browser session. Download any results you want to keep before ending your session. The local entry point `app.py` uses persistent local SQLite history.

## Docker

```powershell
docker build -t xai-sentinel .
docker run --rm -p 127.0.0.1:8501:8501 -v xai-sentinel-artifacts:/app/artifacts xai-sentinel
```

The named volume persists Joblib pipelines and SQLite history. The application is designed for local research use. Load Joblib files only from trusted local sources.
