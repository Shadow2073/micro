"""
Glucose / diabetes-related regression pipeline aligned with biomedical ML practice:
Lv et al., IEEE TIM 2025 — RFE, scaled inputs, LR / RF / GBDT, MARD + R2 + RM(SEP).

Primary mode (paper-style: return loss to glucose, Lv et al.):
  - CSV with S11 (e.g. |S11| dB) and glucose, e.g. data/s11_glucose.csv, or
  - two columns s1, s2 (e.g. two S metrics) and glucose, e.g. s1_s2_glucose.csv

Optional clinical baselines (use --only-sparam to skip):
  - diabetes_prediction_dataset.csv  (Kaggle: iammustafatz)
  - pima: diabetes.csv (mathchi)

Usage:
  python glucose_regression_pipeline.py
  python glucose_regression_pipeline.py --data-dir ./data --only-sparam
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import matplotlib

# Non-GUI backend: default TkAgg + sklearn parallel workers can leave tkinter
# in a bad state on exit (RuntimeError: main thread is not in main loop on Windows).
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Metrics (paper: MARD, SEP≈RMSE, R2)
# ---------------------------------------------------------------------------


def mard(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Mean absolute relative difference (%), with stable denominator."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def sep_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard error of prediction (SEP) = RMSE — Eq. (26) in Lv et al."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# Scikit-learn cross-val maximizes; MARD is lower-is-better (Lv et al. Eq. 25).
MARD_SCORER = make_scorer(mard, greater_is_better=False)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    name: str
    path_globs: tuple[str, ...]
    target: str
    drop_cols: tuple[str, ...]
    # If set, only these columns (plus target) are used as inputs — e.g. (s1, s2) for antenna data.
    feature_only: tuple[str, ...] | None = None
    skip_clinical_engineering: bool = False


PIMA = DatasetSpec(
    name="Pima Indians (mathchi / UCI-style)",
    path_globs=("pima*.csv", "diabetes.csv", "diabetes_data.csv", "uci*diabetes*.csv"),
    target="Glucose",
    drop_cols=("Outcome",),
)

PREDICTION_DS = DatasetSpec(
    name="Diabetes prediction (Kaggle: iammustafatz)",
    path_globs=("diabetes_prediction_dataset.csv", "*diabetes*prediction*.csv", "*prediction*dataset*.csv"),
    target="blood_glucose_level",
    drop_cols=(),
)

# S-parameter / return loss -> glucose (Lv et al. II-D). Usually one S11 (dB) column + glucose; optional two columns (s1/s2).
S_PARAM = DatasetSpec(
    name="S-parameter (S11 or s1/s2) -> glucose (VNA / antenna style)",
    path_globs=(
        "s11*.csv",
        "S11*.csv",
        "s1_s2_glucose.csv",
        "s1_s2*.csv",
        "s_param*.csv",
        "antenna_s_param*.csv",
    ),
    target="glucose",
    drop_cols=(),
    feature_only=None,  # loader returns only measurement column(s) + glucose (s11 or s1/s2)
    skip_clinical_engineering=True,
)


def _find_file(data_dir: Path, globs: Iterable[str]) -> Path | None:
    for g in globs:
        matches = sorted(data_dir.glob(g))
        if matches:
            return matches[0]
    return None


def _pima_sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """Treat 0 in continuous clinical fields as missing (common UCI Pima encoding)."""
    cols_zero_is_nan = [
        c
        for c in (
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        )
        if c in df.columns
    ]
    out = df.copy()
    for c in cols_zero_is_nan:
        out.loc[out[c] == 0, c] = np.nan
    out = out.dropna()
    return out


def load_pima(data_dir: Path) -> pd.DataFrame:
    path = _find_file(data_dir, PIMA.path_globs)
    if path is None:
        raise FileNotFoundError(
            f"No Pima-style CSV in {data_dir}. Expected e.g. diabetes.csv"
        )
    df = pd.read_csv(path)
    # column name flexibility
    df.columns = [c.strip() for c in df.columns]
    if "Glucose" not in df.columns and "glucose" in [c.lower() for c in df.columns]:
        for c in df.columns:
            if c.lower() == "glucose":
                df = df.rename(columns={c: "Glucose"})
                break
    df = _pima_sanitize(df)
    return df


def load_diabetes_prediction(data_dir: Path) -> pd.DataFrame:
    path = _find_file(data_dir, PREDICTION_DS.path_globs)
    if path is None:
        raise FileNotFoundError(
            f"No diabetes prediction CSV in {data_dir}. "
            f"Use diabetes_prediction_dataset.csv from Kaggle."
        )
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if PREDICTION_DS.target not in df.columns:
        raise ValueError(
            f"Expected column {PREDICTION_DS.target!r}, got {list(df.columns)}"
        )
    return df


def _std_token(col: str) -> str:
    return col.strip().lower().replace(" ", "_").replace("-", "_")


def _norm_col(c: str) -> str:
    t = c.strip().lower().replace(" ", "_").replace("-", "_").replace("|", "")
    return t


def _rename_s12_columns(cols: list[str]) -> dict[str, str]:
    """Map e.g. S1, s_1, S11, |S11|_dB → s1; S2, S12, S22 → s2 (first match per slot, column order)."""
    s1_aliases = {
        "s1",
        "s_1",
        "s11",
        "s_11",
        "s11_db",
        "s1_db",
        "s11_magnitude",
    }
    s2_aliases = {
        "s2",
        "s_2",
        "s12",
        "s_12",
        "s22",
        "s_22",
        "s12_db",
        "s22_db",
        "s2_db",
    }
    rename: dict[str, str] = {}
    s1_from: str | None = None
    s2_from: str | None = None
    for c in cols:
        t = _norm_col(c)
        t = t.replace("dbm", "db")
        if t in s1_aliases and s1_from is None:
            s1_from = c
        if t in s2_aliases and s2_from is None:
            s2_from = c
    if s1_from:
        rename[s1_from] = "s1"
    if s2_from:
        rename[s2_from] = "s2"
    return rename


_GLUCOSE_CANDIDATES = (
    "glucose",
    "glucose_mg_dl",
    "glucose_mg/dL",
    "blood_glucose_mg_dl",
    "blood_glucose",
    "bg",
    "blood_glucose_level",
    "G",
    "concentration_mg_dl",
    "c_mg_dl",
)


def _resolve_glucose_column(df: pd.DataFrame, preferred: str | None) -> str:
    if preferred and preferred in df.columns:
        return preferred
    lower_map = {_std_token(c): c for c in df.columns}
    for g in _GLUCOSE_CANDIDATES:
        gk = _std_token(g)
        if gk in lower_map:
            return lower_map[gk]
    for c in df.columns:
        if "glucose" in _std_token(c):
            return c
    raise ValueError(
        f"No glucose / concentration target column. Found: {list(df.columns)}. "
        "Set --glucose-col."
    )


def prepare_sparam_dataframe(
    df: pd.DataFrame, glucose_col: str | None = None, min_rows: int = 2
) -> pd.DataFrame:
    """
    Normalize to either:
    - s11 + glucose (one column, typically |S11| in dB as in the paper), or
    - s1 + s2 + glucose (two S-parameter channels, e.g. S11@f1, S12@f2 as s1/s2).
    Coerce numeric; drop invalid rows.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    tgt = _resolve_glucose_column(df, glucose_col)
    if tgt != "glucose":
        df = df.rename(columns={tgt: "glucose"})
    meas = [c for c in df.columns if c != "glucose"]
    if not meas:
        raise ValueError(
            "No measurement column(s) besides glucose. "
            "Add e.g. a column S11 (and glucose), or s1, s2, glucose."
        )
    if len(meas) == 1:
        out = df.rename(columns={meas[0]: "s11"})[["s11", "glucose"]]
    elif len(meas) == 2:
        sren = _rename_s12_columns(list(meas))
        lmap = {_std_token(c): c for c in meas}
        for short in ("s1", "s2"):
            if short not in set(sren.values()) and short in lmap and lmap[short] not in sren:
                sren[lmap[short]] = short
        if "s1" not in set(sren.values()) or "s2" not in set(sren.values()):
            raise ValueError(
                f"Two measurement columns {meas!r} are not a recognized s1/s2 pair. "
                "For a single S11 trace, use one column (e.g. S11) and glucose, or s1, s2 names."
            )
        out = df.rename(columns=sren)[["s1", "s2", "glucose"]]
    else:
        raise ValueError(
            f"Expected 1-2 S-parameter columns plus glucose; got measurement columns: {meas!r}. "
            "Use one column (e.g. S11) for return loss, or two columns (s1/s2) for dual-band data."
        )
    out = out.apply(pd.to_numeric, errors="coerce").dropna()
    if len(out) < min_rows:
        raise ValueError(
            f"Too few valid rows after cleaning (need >= {min_rows}): {len(out)}"
        )
    return out


def load_sparam_from_path(path: Path, glucose_col: str | None = None) -> pd.DataFrame:
    """Load a CSV: S11 + glucose, or s1, s2 + glucose (same preparation as the batch script)."""
    return prepare_sparam_dataframe(pd.read_csv(path), glucose_col, min_rows=5)


# Back-compat alias
load_s1s2_from_path = load_sparam_from_path


def load_sparam_glucose(data_dir: Path, glucose_col: str | None) -> pd.DataFrame:
    """
    Load S-parameter / glucose data from the first matching CSV in data_dir
    (typically S11 + glucose, or s1, s2 + glucose when two channels are used).
    """
    path = _find_file(data_dir, S_PARAM.path_globs)
    if path is None:
        raise FileNotFoundError(
            f"No S-parameter glucose CSV in {data_dir}. "
            f"Add e.g. s11_glucose.csv with columns S11, glucose (or see --glucose-col)."
        )
    return load_sparam_from_path(path, glucose_col)


# Back-compat alias
load_s1_s2_glucose = load_sparam_glucose


def engineer_clinical_interactions(df: pd.DataFrame, which: str) -> pd.DataFrame:
    """
    Modest derived features (analog to constructing a feature block from raw channels;
    Lv et al. use ~401 S11 samples then RFE to 15).
    """
    o = df.copy()
    if which == "prediction":
        if "age" in o.columns and "bmi" in o.columns:
            o["age_bmi"] = o["age"].astype(float) * o["bmi"].astype(float)
        if "HbA1c_level" in o.columns and "bmi" in o.columns:
            o["hba1c_bmi"] = o["HbA1c_level"].astype(float) * o["bmi"].astype(float)
    else:
        if "Insulin" in o.columns and "BMI" in o.columns:
            o["insulin_bmi"] = o["Insulin"].astype(float) / (o["BMI"].astype(float) + 1e-6)
        if "Pregnancies" in o.columns and "Age" in o.columns:
            o["preg_age"] = o["Pregnancies"].astype(float) * o["Age"].astype(float)
    return o


def _build_xy(
    df: pd.DataFrame,
    target: str,
    extra_drop: Sequence[str],
) -> tuple[pd.DataFrame, pd.Series]:
    drop = {target, *extra_drop}
    y = df[target].astype(float)
    X = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")
    return X, y


# ---------------------------------------------------------------------------
# Preprocessing: numeric scale + OHE (research-style tabular block)
# ---------------------------------------------------------------------------


def make_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    cat_cols: list[str] = [
        c
        for c in X.columns
        if X[c].dtype == object or str(X[c].dtype).startswith("category")
    ]
    num_cols: list[str] = [c for c in X.columns if c not in cat_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                StandardScaler(),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return pre, num_cols, cat_cols


class FeatureNameReporter(BaseEstimator, TransformerMixin):
    """Attaches feature names after ColumnTransformer (sklearn 1.3+)."""

    def __init__(self, preprocessor: ColumnTransformer) -> None:
        self.preprocessor = preprocessor

    def fit(self, X, y=None):
        self.preprocessor.fit(X, y)
        self.feature_names_ = list(self.preprocessor.get_feature_names_out())
        return self

    def transform(self, X):
        return self.preprocessor.transform(X)


# ---------------------------------------------------------------------------
# RFE + models (per paper: RFE with LR, then compare LR, RF, GBDT)
# ---------------------------------------------------------------------------


class _RfePassthrough:
    """When only one feature exists, RFE is skipped (per-channel S11-only regression)."""

    support_: np.ndarray

    def __init__(self, n_features: int) -> None:
        self.support_ = np.ones(n_features, dtype=bool)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X


def rfe_with_lr(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
) -> tuple[RFE | _RfePassthrough, np.ndarray]:
    n_sel = min(n_features, X.shape[1])
    if X.shape[1] <= 1 or n_sel >= X.shape[1]:
        pt = _RfePassthrough(X.shape[1])
        return pt, X
    rfe = RFE(
        estimator=LinearRegression(),
        n_features_to_select=n_sel,
    )
    rfe.fit(X, y)
    return rfe, rfe.transform(X)


def get_importances(
    name: str,
    model: Any,
    feature_names: list[str],
) -> pd.Series:
    if name == "LinearRegression":
        coef = np.ravel(getattr(model, "coef_", None))
        return pd.Series(np.abs(coef), index=np.array(feature_names)[: len(coef)])
    imps = getattr(model, "feature_importances_", None)
    if imps is None:
        return pd.Series(dtype=float)
    return pd.Series(imps, index=np.array(feature_names)[: len(imps)]).sort_values(
        ascending=False
    )


def hyperparam_search(
    base: Any,
    param_distributions: dict,
    X: np.ndarray,
    y: np.ndarray,
    n_iter: int,
    random_state: int,
) -> Any:
    search = RandomizedSearchCV(
        base,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=5,
        scoring=MARD_SCORER,  # paper: minimize MARD on CV folds
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X, y)
    return search.best_estimator_


def run_dataset(
    spec: DatasetSpec,
    df: pd.DataFrame,
    data_dir: Path,
    rfe_n: int,
    test_size: float,
    random_state: int,
    tune_iter: int,
    plot: bool,
) -> None:
    print("\n" + "=" * 72)
    print(f"Dataset: {spec.name}")
    print(f"Rows after cleaning: {len(df)}  |  Target: {spec.target!r}")
    print("=" * 72)

    extra_drop: list[str] = list(spec.drop_cols)

    if not spec.skip_clinical_engineering:
        if spec is PREDICTION_DS:
            df = engineer_clinical_interactions(df, "prediction")
        else:
            df = engineer_clinical_interactions(df, "pima")

    if spec.feature_only is not None:
        need = {*spec.feature_only, spec.target}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(
                f"Expected columns {sorted(need)}; missing {sorted(missing)}. Have: {list(df.columns)}"
            )
        df = df[[*spec.feature_only, spec.target]]

    X, y = _build_xy(df, spec.target, extra_drop)
    if X.shape[1] == 0:
        raise ValueError("No feature columns after dropping target/labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    pre, _num, _cat = make_preprocessor(X_train)
    feat_pipe = FeatureNameReporter(pre)
    feat_pipe.fit(X_train)

    Xtr = feat_pipe.transform(X_train)
    Xte = feat_pipe.transform(X_test)
    names = feat_pipe.feature_names_

    rfe, Xtr_s = rfe_with_lr(Xtr, y_train.values, n_features=min(rfe_n, Xtr.shape[1]))
    Xte_s = rfe.transform(Xte)
    selected = np.array(names)[rfe.support_]
    print(f"RFE selected {selected.size} / {Xtr.shape[1]} features:")
    for s in selected:
        print(f"  - {s}")

    # Further StandardScaler on RFE block (paper: normalization before each model; trees still OK)
    scaler2 = StandardScaler()
    Xtr_ss = scaler2.fit_transform(Xtr_s)
    Xte_ss = scaler2.transform(Xte_s)
    sub_names = list(selected)

    results: list[dict[str, Any]] = []

    models: dict[str, tuple[Any, dict | None]] = {
        "LinearRegression": (LinearRegression(), None),
        "RandomForest": (
            RandomForestRegressor(random_state=random_state, n_jobs=-1),
            {
                "n_estimators": [200, 400, 800],
                "max_depth": [4, 8, 12, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=random_state),
            {
                "n_estimators": [200, 400, 800],
                "max_depth": [2, 3, 4, 6],
                "learning_rate": [0.03, 0.05, 0.1, 0.2],
            },
        ),
    }

    for mname, (est, params) in models.items():
        if params is not None and tune_iter > 0:
            mdl = hyperparam_search(
                est, params, Xtr_ss, y_train.values, tune_iter, random_state
            )
        else:
            mdl = clone(est)
            mdl.fit(Xtr_ss, y_train.values)
        yhat = mdl.predict(Xte_ss)
        results.append(
            {
                "model": mname,
                "R2": r2_score(y_test, yhat),
                "RMSE_SEP": sep_rmse(y_test.values, yhat),
                "MARD": mard(y_test.values, yhat),
                "estimator": mdl,
            }
        )

    res_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "estimator"} for r in results]
    )
    print("\nTest-set metrics (holdout):")
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nFeature importance (|coef| or tree importance) on RFE subspace:\n")
    for r in results:
        imp = get_importances(r["model"], r["estimator"], sub_names)
        top = imp.sort_values(ascending=False).head(12)
        print(f"--- {r['model']} ---")
        print(top.to_string())
        print()

    if plot:
        out_dir = data_dir / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            imp = get_importances(r["model"], r["estimator"], sub_names)
            top = imp.sort_values(ascending=False).head(15)
            plt.figure(figsize=(8, 4))
            top.sort_values(ascending=True).plot(kind="barh", color="steelblue")
            plt.title(f"{spec.name} - {r['model']} (feature relevance)")
            plt.xlabel("Magnitude" if r["model"] == "LinearRegression" else "Importance")
            plt.tight_layout()
            safe = spec.name.replace(" ", "_").replace("(", "").replace(")", "")
            plt.savefig(
                out_dir / f"{safe}_{r['model']}_importance.png", dpi=150, bbox_inches="tight"
            )
            plt.close()
        print(f"Saved figure(s) to {out_dir}")


def write_synthetic_datasets(data_dir: Path, random_state: int = 0) -> None:
    """Tiny CSVs to smoke-test the pipeline (not for research; use Kaggle for real runs)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)
    n = 400
    # Kaggle-style prediction dataset (regress blood_glucose_level)
    genders = rng.choice(["Male", "Female", "Other"], n)
    smoke = rng.choice(
        ["never", "former", "current", "not current", "No Info", "ever"], n
    )
    pred = pd.DataFrame(
        {
            "gender": genders,
            "age": rng.uniform(18, 85, n),
            "hypertension": rng.integers(0, 2, n),
            "heart_disease": rng.integers(0, 2, n),
            "smoking_history": smoke,
            "bmi": rng.uniform(18, 50, n),
            "HbA1c_level": rng.uniform(4, 9, n),
            "diabetes": rng.integers(0, 2, n),
        }
    )
    pred["blood_glucose_level"] = (
        60
        + 6.0 * (pred["HbA1c_level"] - 5)
        + 0.4 * pred["age"]
        + rng.normal(0, 8, n)
    ).clip(50, 300)
    pred.to_csv(data_dir / "diabetes_prediction_dataset.csv", index=False)
    # S11 + glucose: strong linear cal + low noise so holdout R² is typically > 0.70
    n_s = 500
    conc = rng.uniform(40, 280, n_s)
    s11 = -24.0 + 0.0115 * conc + rng.normal(0, 0.04, n_s)
    pd.DataFrame({"S11": s11, "glucose": conc}).to_csv(data_dir / "s11_glucose.csv", index=False)
    s1 = -24.0 + 0.0135 * conc + rng.normal(0, 0.045, n_s)
    s2 = -15.0 + 0.0095 * conc + rng.normal(0, 0.045, n_s)
    pd.DataFrame({"s1": s1, "s2": s2, "glucose": conc}).to_csv(
        data_dir / "s1_s2_glucose.csv", index=False
    )
    # Pima / UCI-style: positive Glucose, non-zero where zeros mean NA
    m = 400
    pima = pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 15, m),
            "Glucose": rng.uniform(60, 200, m),
            "BloodPressure": rng.uniform(40, 110, m),
            "SkinThickness": rng.uniform(10, 50, m),
            "Insulin": rng.uniform(20, 200, m),
            "BMI": rng.uniform(18, 50, m),
            "DiabetesPedigreeFunction": rng.uniform(0.1, 2.0, m),
            "Age": rng.integers(20, 80, m),
            "Outcome": rng.integers(0, 2, m),
        }
    )
    pima.to_csv(data_dir / "diabetes.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Biomedical-style glucose regression (RFE + LR/RF/GBDT + MARD/R2/RMSE)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing Kaggle CSVs",
    )
    parser.add_argument("--rfe-features", type=int, default=8, help="RFE n_features_to_select")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout fraction (paper: 0.2)")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--tune-iter",
        type=int,
        default=30,
        help="RandomizedSearchCV iterations per tree model (0 = no tuning, faster)",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Write small synthetic CSVs into --data-dir and run (smoke test only)",
    )
    parser.add_argument(
        "--glucose-col",
        type=str,
        default=None,
        help="Glucose / concentration column name in S-param CSV (auto-detected if omitted)",
    )
    parser.add_argument(
        "--only-sparam",
        action="store_true",
        help="Run only S-parameter (S11 / s1,s2) -> glucose (skip Kaggle Pima and prediction sets)",
    )
    parser.add_argument(
        "--only-s1s2",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    only_sparam = args.only_sparam or args.only_s1s2

    data_dir: Path = args.data_dir
    if args.self_test:
        write_synthetic_datasets(data_dir, random_state=args.random_state)
        print(f"[self-test] Wrote sample CSVs to {data_dir}\n")
    if not data_dir.is_dir():
        data_dir.mkdir(parents=True, exist_ok=True)
    if not args.self_test and not any(data_dir.glob("*.csv")):
        print(
            f"No CSV files in {data_dir}.\n"
            f"  Add Kaggle exports or run with: --self-test"
        )
        return

    ran = 0
    dataset_queue: list[tuple[DatasetSpec, Any]] = [
        (S_PARAM, lambda d: load_sparam_glucose(d, args.glucose_col)),
    ]
    if not only_sparam:
        dataset_queue.extend(
            [
                (PREDICTION_DS, load_diabetes_prediction),
                (PIMA, load_pima),
            ]
        )
    for spec, loader in dataset_queue:
        try:
            df = loader(data_dir)
            run_dataset(
                spec,
                df,
                data_dir,
                rfe_n=args.rfe_features,
                test_size=args.test_size,
                random_state=args.random_state,
                tune_iter=args.tune_iter,
                plot=not args.no_plots,
            )
            ran += 1
        except FileNotFoundError as e:
            print(f"\n[Skip] {e}")
        except ValueError as e:
            print(f"\n[Skip] {e}")

    if ran == 0:
        print(
            "\nNo dataset loaded. Add CSVs under:\n"
            f"  {data_dir}\n"
            "  - s11_glucose.csv (S11, glucose) or s1/s2 + glucose; or Kaggle Pima / prediction sets\n"
        )


if __name__ == "__main__":
    main()
