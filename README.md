# Adaptive ML with Concept Drift Detection

A comparative study of **static vs adaptive machine learning** under concept drift, using real-world streaming datasets. Implements online learning, statistical drift detection (DDM + ADWIN), and trigger-based model retraining.

---

## What This Covers

### Datasets
| Dataset | Samples | Task | Drift Severity |
|---|---|---|---|
| [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | 284,807 | Binary classification (fraud detection) | High — KS > 0.4 on key features |
| [Electricity](https://github.com/scikit-multiflow/streaming-datasets) | 45,312 | Binary classification (price direction) | Very high — KS > 0.8 on price features |

Data is split into 3 chronological periods (P1 40% / P2 30% / P3 30%) to simulate distribution shift over time.

### Models Compared
- **Random Forest** — batch learner, balanced class weights
- **LightGBM** — batch learner, efficient with sliding window retraining
- **Hoeffding Tree** (via `river`) — online learner, incrementally updated sample-by-sample

### Adaptation Strategies

| Strategy | Description |
|---|---|
| Static | Train once on P1, evaluate on P2 and P3 unchanged |
| Adaptive (Full Window) | Retrain on P1 + P2 before evaluating on P3 |
| Adaptive (Sliding Window) | Retrain on P2 only (recent data) before evaluating on P3 |
| Adaptive (Recent Half) | Retrain on tail 50% of P2 before evaluating on P3 |
| Trigger-based (DDM) | Retrain automatically when DDM signals drift in the error stream |
| Trigger-based (ADWIN) | Retrain automatically when ADWIN detects a shift in error rate |

### Drift Detection
- **KS Test** — statistical feature-level drift analysis across periods
- **DDM** (Drift Detection Method) — monitors binary error signal, fires warning/drift alerts
- **ADWIN** — adaptive windowing on continuous error rate, auto-adjusts sensitivity

---

## Key Results

| Dataset | Model | Static F1 (P3) | Adaptive F1 (P3) | Change |
|---|---|---|---|---|
| Credit Card | LightGBM | 0.5870 | 0.7094 | +0.1224 |
| Credit Card | Random Forest | 0.8152 | 0.8022 | -0.0130 |
| Credit Card | Hoeffding Tree | 0.6667 | 0.5217 | -0.1450 |
| Electricity | Hoeffding Tree | 0.6832 | 0.7135 | +0.0303 |
| Electricity | Random Forest | 0.6728 | 0.6957 | +0.0229 |
| Electricity | LightGBM | 0.6687 | 0.6878 | +0.0191 |

**DDM + ADWIN trigger retraining:**
- Credit Card: 17 DDM drift events, 1 ADWIN event → 18 trigger retrains
- Electricity: 65 DDM drift events, 18 ADWIN events → 83 trigger retrains

---

## Visualizations Generated

| File | Description |
|---|---|
| `ks_heatmap_both.png` | KS statistic heatmaps per feature, both datasets |
| `drift_distribution.png` | Feature distribution shift across P1/P2/P3 |
| `ddm_adwin_drift_detection.png` | Rolling error rate + DDM/ADWIN drift markers + retrain events |
| `auc_roc_curves.png` | AUC-ROC curves for adaptive models at Period 3 |
| `f1_all_models.png` | F1-score trajectory over time for all models |
| `period3_heatmap.png` | All metrics heatmap at Period 3: Static vs Adaptive |
| `confusion_matrices.png` | Raw + normalised confusion matrices at Period 3 |
| `window_strategy.png` | F1-score comparison across retraining window strategies |

---

## Setup

### Run on Google Colab (recommended)
Upload `adaptive_ml.ipynb` to [colab.research.google.com](https://colab.research.google.com) and run all cells. The notebook handles all installs and data downloads automatically (requires a Kaggle API key for the Credit Card dataset).

### Run locally

```bash
pip install numpy==2.0.2 scipy==1.13.1 scikit-learn==1.5.2 lightgbm==4.6.0 river==0.24.2
pip install pandas matplotlib seaborn kaggle
```

Download datasets:
- Credit Card: `kaggle datasets download -d mlg-ulb/creditcardfraud`
- Electricity: fetched automatically via `wget` in the notebook

---

## Tech Stack

| Library | Purpose |
|---|---|
| `scikit-learn` | Random Forest, preprocessing, metrics |
| `lightgbm` | Gradient boosted trees |
| `river` | Hoeffding Tree (online learning), DDM, ADWIN |
| `scipy` | KS drift test |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Visualizations |
