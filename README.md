# Glucose regression (S-parameters + clinical datasets)

Python project: train regressors for glucose (or related targets), evaluate with holdout metrics, and a small Streamlit app for S-parameter inputs.

## Requirements

- **Python 3.10+** recommended (3.9+ should work with listed packages).
- No GPU required.

## Run on another machine (after GitHub clone)

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. **Create and activate a virtual environment** (recommended)

   - Windows (PowerShell):

     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```

   - macOS / Linux:

     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Data folder**

   - The repo may include CSVs under `data/`. If not, either:
     - add your own CSVs (see **Expected data files** below), or
     - generate small synthetic CSVs for a smoke test (see **Synthetic data** below).

## What to run

### Full regression pipeline (CLI)

From the project root (same directory as `glucose_regression_pipeline.py`):

```bash
python glucose_regression_pipeline.py
```

Useful options:

| Option | Purpose |
|--------|---------|
| `--data-dir path\to\data` | CSV directory (default: `./data`) |
| `--self-test` | Write synthetic CSVs into `--data-dir`, then run the pipeline |
| `--only-sparam` | Only S-parameter → glucose datasets (skip Pima / Kaggle-style prediction set) |
| `--no-plots` | Skip saving matplotlib figures |
| `--tune-iter N` | Randomized search iterations for tree models (`0` = faster, no tuning) |

Examples:

```bash
python glucose_regression_pipeline.py --self-test
python glucose_regression_pipeline.py --data-dir ./data --only-sparam --no-plots
```

Figures (unless `--no-plots`) are written under `data/` next to the CSVs.

### Streamlit UI (S11 / s1,s2 → glucose)

From the project root:

```bash
streamlit run streamlit_app.py
```

In the sidebar, set **Path to training CSV** to a file such as `data/s11_glucose.csv` or `data/s1_s2_glucose.csv`. Use **Reload model from CSV** after changing the file or hyperparameters.

### Programmatic training (`s1s2_model`)

Import `train_from_csv_with_validation` or `train_from_data_dir` from `s1s2_model.py` if you want to embed training in another script.

## Expected data files

Place CSVs in `data/` (or your `--data-dir`):

| File | Role |
|------|------|
| `s11_glucose.csv` | Columns include `S11` and a glucose/concentration column (e.g. `glucose`) |
| `s1_s2_glucose.csv` | Columns `s1`, `s2`, and glucose/concentration |
| `diabetes_prediction_dataset.csv` | Kaggle-style features + target `blood_glucose_level` |
| `diabetes.csv` | Pima / UCI-style columns including `Glucose` as target |

Column names for glucose may be auto-detected; see `--glucose-col` in the pipeline CLI.

## Synthetic data (how it is generated)

Synthetic CSVs are **not** real clinical data. They exist to **smoke-test** the pipeline without downloading Kaggle sets.

They are created in code by `write_synthetic_datasets()` in `glucose_regression_pipeline.py`, which runs when you pass **`--self-test`**. Summary:

1. **`diabetes_prediction_dataset.csv`** (400 rows): Random demographics and labs; `blood_glucose_level` = `60 + 6*(HbA1c_level - 5) + 0.4*age + noise`, clipped to [50, 300].

2. **`s11_glucose.csv`** (500 rows): Random concentration `glucose` in [40, 280]; `S11` = `-24 + 0.0115*glucose + small Gaussian noise` (designed so holdout R² is often above ~0.7).

3. **`s1_s2_glucose.csv`** (500 rows): Same concentrations; `s1` and `s2` are separate linear functions of `glucose` plus small noise.

4. **`diabetes.csv`** (400 rows): Random Pima-like columns; **classification-style** `Outcome` is random here (the synthetic Pima file is for column/schema testing, not faithful outcomes).

Randomness uses NumPy’s `default_rng` with the pipeline’s `--random-state` when invoked via `--self-test`.

## Other docs

See `MODEL_PRESENTATION_GUIDE.md` for presentation-oriented notes on the modeling story.
