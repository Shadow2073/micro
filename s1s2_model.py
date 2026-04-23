"""
Train and predict glucose from S-parameter data (S11, or s1/s2) — same pipeline as the batch script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from glucose_regression_pipeline import (
    FeatureNameReporter,
    hyperparam_search,
    load_sparam_from_path,
    load_sparam_glucose,
    make_preprocessor,
    mard,
    rfe_with_lr,
    sep_rmse,
)

ModelName = Literal["LinearRegression", "RandomForest", "GradientBoosting"]


class SparamGlucosePredictor:
    """Fitted S-parameter (S11, or s1/s2) -> glucose: preprocess, RFE, second scaler, regressor."""

    def __init__(self) -> None:
        self.feat_pipe: FeatureNameReporter | None = None
        self.rfe: RFE | None = None
        self.scaler2: StandardScaler | None = None
        self.model: Any = None
        self.model_name: str = ""
        self.sub_feature_names: list[str] = []
        self.feature_columns_: list[str] = []  # e.g. ["s11"] or ["s1", "s2"]

    def fit(
        self,
        df: pd.DataFrame,
        *,
        rfe_n: int = 4,
        random_state: int = 42,
        tune_iter: int = 0,
        model_name: ModelName = "GradientBoosting",
    ) -> SparamGlucosePredictor:
        """
        Expects columns: glucose, plus s11 OR (s1 and s2). Uses all rows.
        rfe_n is capped to the number of input features.
        """
        if "glucose" not in df.columns:
            raise ValueError(f"DataFrame must have 'glucose'. Got: {list(df.columns)}")
        feats = [c for c in df.columns if c != "glucose"]
        if not feats:
            raise ValueError("No S-parameter feature columns (s11 or s1/s2).")
        self.feature_columns_ = list(feats)
        X = df[feats].copy()
        y = df["glucose"].astype(float)

        n_feat = min(rfe_n, X.shape[1])
        pre, _, _ = make_preprocessor(X)
        self.feat_pipe = FeatureNameReporter(pre)
        self.feat_pipe.fit(X)
        Xtr = self.feat_pipe.transform(X)
        names = self.feat_pipe.feature_names_

        self.rfe, Xr = rfe_with_lr(Xtr, y.values, n_features=max(1, n_feat))
        n_list = list(np.array(names, dtype=object)[self.rfe.support_])
        self.sub_feature_names = [str(n) for n in n_list]

        self.scaler2 = StandardScaler()
        Xss = self.scaler2.fit_transform(Xr)

        if model_name == "LinearRegression":
            est, params = LinearRegression(), None
        elif model_name == "RandomForest":
            est, params = (
                RandomForestRegressor(random_state=random_state, n_jobs=-1),
                {
                    "n_estimators": [200, 400, 800],
                    "max_depth": [4, 8, 12, 20, None],
                    "min_samples_leaf": [1, 2, 4],
                },
            )
        else:
            est, params = (
                GradientBoostingRegressor(random_state=random_state),
                {
                    "n_estimators": [200, 400, 800],
                    "max_depth": [2, 3, 4, 6],
                    "learning_rate": [0.03, 0.05, 0.1, 0.2],
                },
            )

        if params is not None and tune_iter > 0:
            self.model = hyperparam_search(
                est, params, Xss, y.values, tune_iter, random_state
            )
        else:
            self.model = clone(est)
            self.model.fit(Xss, y.values)
        self.model_name = model_name
        return self

    def predict(self, *values: float) -> float:
        if (
            self.feat_pipe is None
            or self.rfe is None
            or self.scaler2 is None
            or self.model is None
        ):
            raise RuntimeError("Model is not fitted. Call .fit() first.")
        if len(values) != len(self.feature_columns_):
            raise ValueError(
                f"Need {len(self.feature_columns_)} value(s) ({self.feature_columns_}), got {len(values)}"
            )
        X = pd.DataFrame([list(values)], columns=self.feature_columns_)
        x1 = self.feat_pipe.transform(X)
        x2 = self.rfe.transform(x1)
        x3 = self.scaler2.transform(x2)
        return float(self.model.predict(x3)[0])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        payload = {
            "feat_pipe": self.feat_pipe,
            "rfe": self.rfe,
            "scaler2": self.scaler2,
            "model": self.model,
            "model_name": self.model_name,
            "sub_feature_names": self.sub_feature_names,
            "feature_columns_": self.feature_columns_,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> SparamGlucosePredictor:
        path = Path(path)
        p = cls()
        d = joblib.load(path)
        p.feat_pipe = d["feat_pipe"]
        p.rfe = d["rfe"]
        p.scaler2 = d["scaler2"]
        p.model = d["model"]
        p.model_name = d.get("model_name", "")
        p.sub_feature_names = d.get("sub_feature_names", [])
        p.feature_columns_ = d.get("feature_columns_", [])
        return p


# Backward-compatible alias
S1S2GlucosePredictor = SparamGlucosePredictor


def train_from_csv(
    csv_path: str | Path,
    *,
    glucose_col: str | None = None,
    rfe_n: int = 4,
    random_state: int = 42,
    tune_iter: int = 0,
    model_name: ModelName = "GradientBoosting",
) -> SparamGlucosePredictor:
    df = load_sparam_from_path(Path(csv_path), glucose_col)
    p = SparamGlucosePredictor()
    p.fit(
        df,
        rfe_n=rfe_n,
        random_state=random_state,
        tune_iter=tune_iter,
        model_name=model_name,
    )
    return p


def train_from_csv_with_validation(
    csv_path: str | Path,
    *,
    glucose_col: str | None = None,
    rfe_n: int = 4,
    random_state: int = 42,
    tune_iter: int = 0,
    model_name: ModelName = "GradientBoosting",
    test_size: float = 0.2,
) -> tuple[SparamGlucosePredictor, dict[str, float]]:
    """
    Fit a model on all data for prediction, and report holdout metrics (80/20) for the UI.
    'Accuracy' in regression: R2 (variance explained) and % of test points within 15/20% of true glucose.
    """
    path = Path(csv_path)
    df = load_sparam_from_path(path, glucose_col)
    if len(df) < 10:
        raise ValueError("Need at least 10 rows to compute validation metrics.")
    tr, te = train_test_split(df, test_size=test_size, random_state=random_state)
    p_val = SparamGlucosePredictor()
    p_val.fit(
        tr,
        rfe_n=rfe_n,
        random_state=random_state,
        tune_iter=tune_iter,
        model_name=model_name,
    )
    x_te = te[p_val.feature_columns_].to_numpy()
    yhat = np.array([p_val.predict(*x_te[i]) for i in range(len(te))], dtype=np.float64)
    y = te["glucose"].to_numpy(dtype=np.float64)
    r2 = float(r2_score(y, yhat))
    rel = np.abs(y - yhat) / np.maximum(np.abs(y), 1e-8)
    p_full = SparamGlucosePredictor()
    p_full.fit(
        df,
        rfe_n=rfe_n,
        random_state=random_state,
        tune_iter=tune_iter,
        model_name=model_name,
    )
    metrics: dict[str, float] = {
        "r2": r2,
        "r2_pct": 100.0 * r2,
        "mard": mard(y, yhat),
        "rmse": sep_rmse(y, yhat),
        "within_20_rel_pct": float((rel <= 0.20).mean() * 100.0),
        "within_15_rel_pct": float((rel <= 0.15).mean() * 100.0),
        "n_train": float(len(tr)),
        "n_test": float(len(te)),
    }
    return p_full, metrics


def train_from_data_dir(
    data_dir: str | Path,
    *,
    glucose_col: str | None = None,
    rfe_n: int = 4,
    random_state: int = 42,
    tune_iter: int = 0,
    model_name: ModelName = "GradientBoosting",
) -> SparamGlucosePredictor:
    df = load_sparam_glucose(Path(data_dir), glucose_col)
    p = SparamGlucosePredictor()
    p.fit(
        df,
        rfe_n=rfe_n,
        random_state=random_state,
        tune_iter=tune_iter,
        model_name=model_name,
    )
    return p
