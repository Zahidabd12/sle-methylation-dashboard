# SLE DNA Methylation Clinical Classification Dashboard (`GSE249639`)

Interactive **Streamlit** clinical inference simulation dashboard for **Systemic Lupus Erythematosus (SLE)** classification using sorted monocyte DNA methylation $\beta$-values (`cMO`, `iMO`, `ncMO`).

## Key Features
- **1-Click Held-Out Demo & CSV Upload:** Inspect unseen test-fold donors instantaneously from the sidebar or upload custom patient `.csv` files (single or multi-row batch).
- **Strictly Leak-Free Pipeline:** `SimpleImputer`, `StandardScaler`, and classifiers (**Regularized Logistic Regression** & **XGBoost**) are fitted exclusively on the training fold of a donor-grouped split (`StratifiedGroupKFold`, 0% donor overlap).
- **Actual vs. Predicted Comparison:** High-contrast comparison cards displaying ground-truth clinical diagnosis, donor metadata, monocyte subset, predicted SLE probability, confidence tier, and concordance status (`MATCH / CORRECT` vs. `MISMATCH`).
- **Per-Probe Explainability:** Interactive Plotly horizontal bar chart showing per-CpG contributions (standardized value × LR coefficient for Logistic Regression; exact TreeSHAP via `xgboost` for XGBoost) alongside a compact biomarker table (*IFI44L*, *MX1*, *PLSCR1*, *TRAF3*, *DTX3L;PARP9*, *IFIT1*).

## Quick Start

```bash
pip install -r requirements.txt
python export_demo_artifacts.py
streamlit run app.py
```

### Linking Real Preprocessed `GSE249639` Data
```bash
python export_demo_artifacts.py --data-path path/to/3_dataset_final_siap_latih.parquet
```

## Deploy to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and connect this repository.
2. Set **Main file path** to `app.py`.
3. Click **Deploy** — on first launch, click **Generate Demo Artifacts Now** (or commit pre-exported `model_artifact.joblib` and `held_out_test_samples.csv`).
