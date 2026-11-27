# TRUSTPAY AI — Explainable Transaction Fraud Detection

TRUSTPAY AI is a research prototype for transaction fraud-risk analysis. It combines transaction feature engineering, machine-learning experiments, model explainability, fairness analysis, and an interactive Streamlit dashboard.

> **Research/demo disclaimer:** This repository uses a synthetic demonstration dataset. It is not affiliated with, endorsed by, or deployed by Paytm or any payment provider. The current model is **not production-ready** and must not be used to make real payment decisions.

## Project objectives

- Explore transaction patterns and engineer features for fraud-risk modelling.
- Compare baseline and alternative machine-learning models.
- Evaluate performance using metrics suitable for imbalanced classification.
- Inspect model explanations using SHAP.
- Review performance across customer activity segments.
- Demonstrate transaction scoring and analytics through a Streamlit dashboard.

## Dataset

The project uses a synthetic dataset containing **25,000 transaction records**. Fields include transaction amount, 30-day average amount, amount deviation ratio, merchant category, payment channel, device information, transaction counts, distance from the customer's usual location, failed PIN attempts, customer tenure, network quality, and the `is_fraud` target.

Identifiers and audit-only fields are excluded from model inputs.

**Important:** Synthetic data is useful for demonstrating a workflow, but it cannot establish real-world fraud-detection effectiveness.

## Workflow

1. Data generation and exploration.
2. Preprocessing and separation of model features, target labels, and audit metadata.
3. Chronological split: 70% training, 15% validation, and 15% testing.
4. Feature engineering, including time-based, log-transformed, and transaction-velocity features.
5. Model experiments: Logistic Regression, Random Forest, Gradient Boosting, and an oversampled Logistic Regression experiment.
6. SHAP-based explainability.
7. Responsible AI review across customer activity segments.
8. Performance investigation, including class imbalance and overfitting.
9. Streamlit dashboard for transaction scoring, analytics, history, and report exports.

## Repository structure

```text
TRUSTPAY_AI/
├── app/
│   ├── app.py
│   └── app_backup_v1.py
├── data/
│   ├── raw/
│   │   └── trustpay_transactions.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_validation.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_validation.csv
│       ├── y_test.csv
│       └── audit_*.csv
├── models/
│   └── *.pkl
├── notebooks/
│   ├── 01_data_generation.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_*.ipynb
│   ├── 04_*.ipynb
│   ├── 05_*.ipynb
│   ├── 06_realtime_fraud_scoring.ipynb
│   ├── 07_*.ipynb
│   ├── 08_*.ipynb
│   └── 09_model_improvement_and_comparison.ipynb
├── reports/
├── visualizations/
└── README.md
```

Notebook names may vary slightly depending on the files in your local repository. Avoid uploading private data, credentials, or personally identifiable information.

## Model results

The selected baseline is **Original Logistic Regression**. Its recorded results on the held-out synthetic test set are:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.5130 |
| PR-AUC | 0.0342 |
| Precision | 0.0176 |
| Recall | 0.8507 |
| F1-score | 0.0344 |
| Classification threshold | 0.3306 |

The threshold was selected using validation data with an F2-oriented criterion, then evaluated on the held-out test set.

These results indicate weak separation between legitimate and fraudulent transactions and a high false-positive burden at the selected threshold. Recall is relatively high, but precision is very low. This model is a baseline for investigation, not a reliable operational fraud detector.

## Explainability and responsible AI

- SHAP was used to inspect which engineered features most influenced model predictions.
- Group-level metrics were reviewed across the available `customer_activity_segment` values.
- Similar group false-positive rates do not, by themselves, prove that a model is fair.
- The available segment is an audit grouping, not a substitute for a complete legal or protected-attribute fairness assessment.

All explanations and fairness observations are limited by the synthetic nature and design of the dataset.

## Run the project

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd TRUSTPAY_AI
```

Replace the URL with your actual GitHub repository URL.

### 2. Create and activate an environment (recommended)

```bash
conda create -n trustpay-ai python=3.11 -y
conda activate trustpay-ai
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter notebook streamlit altair reportlab shap joblib
```

Additional packages may be needed depending on the notebook cells and your environment.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in numerical order and run them in sequence. The notebooks expect datasets and saved model artifacts in the project folders.

### 5. Launch the Streamlit dashboard

```bash
cd app
streamlit run app.py
```

Some dashboard functions depend on the saved model and preprocessing artifacts being present in the expected paths.

## Reproducibility notes

- The documented data split is chronological: 70% training, 15% validation, and 15% testing.
- Keep validation and test data separate. Do not select thresholds or tune models using test labels.
- Run notebooks in order so required datasets, preprocessing objects, and model files are created.
- Only load model files from trusted sources.
- Results can vary if data-generation settings, random seeds, package versions, or preprocessing steps change.

## Limitations and future improvements

- Use appropriately authorized, privacy-protected, representative data before making real-world claims.
- Improve feature quality and investigate why fraud and legitimate transaction probabilities overlap.
- Reduce false positives while maintaining an acceptable level of fraud detection.
- Validate calibration, stability, and performance over time.
- Expand fairness evaluation only where appropriate, lawful, and supported by reliable data.
- Add automated tests to ensure training-time and real-time feature engineering remain identical.
- Conduct security, privacy, monitoring, and human-review assessments before operational use.

## Disclaimer

TRUSTPAY AI is an educational/research demonstration. It does not provide financial advice, guarantee fraud detection, or authorize blocking or approving payments. Do not use it with real customer data unless you have the necessary permissions, safeguards, and legal basis.
