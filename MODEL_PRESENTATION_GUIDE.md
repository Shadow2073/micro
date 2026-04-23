# Glucose Regression from S-Parameters — Presentation Guide

This document summarizes the **workflow, methods, metrics, and commands** for presenting the project. It mirrors the implementation in this folder (`micro`).

---

## 1. Motivation and reference work

- **Goal:** Estimate **blood glucose** (or a proxy concentration in the same units as your labels) from **microwave / S-parameter–style inputs**, in the spirit of noninvasive glucose sensing research.
- **Reference paper:** Lv *et al.*, *IEEE Transactions on Instrumentation and Measurement*, 2025 — *An Antenna Sensor for Noninvasive Blood Glucose Detection Based on Multiloop CSRR*.  
  - The paper maps **return loss / S-parameter features** to **glucose concentration** using **regression**, with **normalization**, **recursive feature elimination (RFE)**, and models such as **linear regression, random forest, and gradient boosting**, evaluated with **R²**, **SEP/RMSE**, and **MARD**.
- **This codebase** uses the **same statistical idea** on **tabular CSV data**: one or two S-related columns (e.g. **S11 in dB**, or **s1/s2**) plus a **glucose** column, instead of 401 raw frequency samples from a VNA trace.

---

## 2. What the model predicts

- **Task:** **Regression** — predict a **continuous** glucose value.
- **Inputs (after CSV loading):**
  - **Primary (typical):** **`S11`** (single column) + **`glucose`** (reference labels), *or*
  - **Optional:** **`s1`, `s2`** (two S-parameter channels) + **`glucose`**.
- **Output:** Predicted glucose in **the same units** as the `glucose` column in your training file (often mg/dL if labels are mg/dL).

**Not** a medical device: suitable for **research, lab calibration, and coursework presentations** only.

---

## 3. Data format (CSV)

Place files under `data/` (or any folder you pass with `--data-dir`).

| Use case | Columns (examples) | File name examples |
|----------|--------------------|--------------------|
| Single return loss | `S11`, `glucose` | `s11_glucose.csv` |
| Two channels | `s1`, `s2`, `glucose` | `s1_s2_glucose.csv` |

- Column names are **auto-normalized** (e.g. `S11`, `s11`, `s_11` → internal `s11`).
- The **glucose** target can also be named `blood_glucose_level`, `Glucose`, etc.; use `--glucose-col` if needed.
- **Synthetic demo data** can be regenerated with:
  ```text
  python glucose_regression_pipeline.py --self-test
  ```

---

## 4. End-to-end pipeline (batch script)

**Script:** `glucose_regression_pipeline.py`

### 4.1 High-level steps

1. **Load CSV** — S-parameter block + glucose (and optional clinical datasets for comparison).
2. **Optional feature engineering** — For Kaggle/Pima tables only: simple clinical interaction terms (not applied to pure S-parameter CSVs).
3. **Preprocessing**
   - **Numeric:** `StandardScaler` (zero mean, unit variance per feature).
   - **Categorical (if any):** one-hot encoding.
4. **Recursive feature elimination (RFE)** — Uses **linear regression** as the importance model; keeps up to `--rfe-features` components. If there is only **one** input feature (S11 only), RFE is bypassed (pass-through).
5. **Second scaling** — `StandardScaler` on the **RFE-selected** feature block (aligned with the paper’s “normalize before each model” flow).
6. **Models (trained and compared on a holdout split)**
   - **Linear Regression**
   - **Random Forest**
   - **Gradient Boosting** (GBDT)
7. **Hyperparameter search (optional)** — `RandomizedSearchCV` with **5-fold CV**; optimization uses **MARD** as the score (lower is better), `--tune-iter` controls how many random trials.

### 4.2 Train / test split

- Default **80% train / 20% test** (`--test-size 0.2`), same idea as the paper’s 8:2 split.

### 4.3 Command-line examples

```text
cd path\to\micro
pip install -r requirements.txt

# Regenerate synthetic S11 + s1/s2 + clinical demo CSVs
python glucose_regression_pipeline.py --self-test

# Run S-parameter block only (skip Kaggle Pima / prediction sets)
python glucose_regression_pipeline.py --only-sparam --data-dir ./data

# Faster (no tree hyperparameter search)
python glucose_regression_pipeline.py --only-sparam --tune-iter 0 --no-plots
```

---

## 5. Evaluation metrics (what to show in slides)

All are **standard for regression** in this type of paper.

| Metric | Meaning |
|--------|---------|
| **R²** (coefficient of determination) | Fraction of **variance in true glucose** explained by the model (1.0 = perfect on that set; can be negative if the model is worse than predicting the mean). |
| **RMSE / SEP** | Root mean square error — typical error **in the same units as glucose** (e.g. mg/dL). |
| **MARD** | Mean **absolute relative difference** (%) — average of \|y − ŷ\| / \|y\| × 100 (with a small floor on \|y\| to avoid division by zero). Used in the paper for CV tuning. |

**Note:** “Accuracy” in **classification** (e.g. % correct class) does **not** apply here; for presentations you can say **“variance explained (R²)”** or **“error in mg/dL (RMSE)”** instead.

---

## 6. Interactive app (Streamlit)

**Script:** `streamlit_app.py`

```text
streamlit run streamlit_app.py
```

**Behavior:**

1. Loads a training CSV (default: `data/s11_glucose.csv`).
2. Computes **validation on a 20% holdout** (fixed random seed) and shows:
   - **Accuracy (R²)** — R² × 100% (variance explained on the holdout).
   - **Within 20% of true** — % of test points with relative error ≤ 20%.
   - **RMSE**, **MARD** on the holdout.
3. Trains the **final predictor on all rows** for the **Predict** button (so the demo uses maximum data for inference).
4. User enters **S11** (or **s1** and **s2** if the file has two inputs) and gets an estimated glucose.

**Target line in the UI:** R² ≥ **70%** variance explained on the holdout is highlighted as meeting a **demo target** (synthetic data is tuned to exceed this; **real** data may differ).

---

## 7. Code map (for Q&A)

| File | Role |
|------|------|
| `glucose_regression_pipeline.py` | Full batch pipeline: loading, scaling, RFE, three models, plots, synthetic data. |
| `s1s2_model.py` | `SparamGlucosePredictor`: same modeling path for **training + `predict()`**; `train_from_csv_with_validation()` for **app metrics**. |
| `streamlit_app.py` | Web UI + holdout metrics + prediction. |
| `requirements.txt` | Python dependencies (e.g. `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `streamlit`). |
| `data/*.csv` | Training examples; `s11_glucose.csv` / `s1_s2_glucose.csv` for S-parameter demos. |

---

## 8. Limitations (worth one slide)

- **Calibration:** Results depend on **how** S11 was measured (frequency, setup) and **reference glucose** quality.
- **Generalization:** A model fit on one device or population **does not** automatically transfer.
- **Regression vs. device claims:** This is a **research / teaching** pipeline, not a substitute for **regulated** glucose measurement.
- **Paper vs. implementation:** The paper uses **many** frequency samples; this project uses **one S11** (or two channels) per row for clarity and smaller CSVs.

---

## 9. Suggested slide outline (10–15 minutes)

1. **Title** — Glucose estimation from S-parameters (CSRR / VNA motivation).
2. **Reference** — Lv *et al.*, TIM 2025: S-parameters → concentration, ML regression, MARD/R².
3. **Our setup** — Tabular CSV: S11 (+ optional second channel) + labeled glucose.
4. **Pipeline diagram** — Load → scale → RFE (LR) → scale → LR / RF / GBDT.
5. **Metrics** — R², RMSE, MARD; train/test 80/20.
6. **Demo** — Show `streamlit run` and a prediction; show **R²** on holdout.
7. **Limitations** — Calibration, not clinical.
8. **Q&A**

---

## 10. One-page checklist before presenting

- [ ] Run `pip install -r requirements.txt`
- [ ] Run `python glucose_regression_pipeline.py --self-test` if you need fresh demo CSVs
- [ ] Run `streamlit run streamlit_app.py` and confirm the app opens
- [ ] Know your definition of **R²** vs **“accuracy”** (regression vs classification)
- [ ] State clearly: **research / educational use only**

---

*Generated for the `micro` glucose–S-parameter project. Update paths if you move the folder.*
