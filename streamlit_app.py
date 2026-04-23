"""
Streamlit UI: S11 (or s1/s2) in, glucose out, with holdout validation metrics in the app.

  streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from s1s2_model import SparamGlucosePredictor, train_from_csv_with_validation

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "data" / "s11_glucose.csv"
MODELS = ("GradientBoosting", "RandomForest", "LinearRegression")
R2_TARGET = 0.70  # "over 70% accuracy" = >70% variance explained (R2)

st.set_page_config(page_title="Glucose from S11", layout="centered")


@st.cache_resource
def _load_model_and_metrics(
    path_str: str,
    model_name: str,
    tune_iter: int,
    rfe_n: int,
) -> tuple[SparamGlucosePredictor, dict[str, float]]:
    return train_from_csv_with_validation(
        path_str,
        glucose_col=None,
        rfe_n=rfe_n,
        random_state=42,
        tune_iter=tune_iter,
        model_name=model_name,  # type: ignore[arg-type]
    )


def main() -> None:
    st.title("Glucose estimate from S-parameter data (S11)")


    with st.sidebar:
        st.header("Training data")
        csv_path = st.text_input(
            "Path to training CSV (S11 + glucose, or s1, s2 + glucose)",
            value=str(DEFAULT_CSV),
        )
        model_name = st.selectbox("Regressor", MODELS, index=0)
        tune_iter = st.number_input("Hyperparam search iterations (0 = fast)", 0, 200, 0, 5)
        rfe_n = st.number_input("RFE max feature count", 1, 8, 4, 1)
        if st.button("Reload model from CSV"):
            st.cache_resource.clear()
            st.rerun()

    path = Path(csv_path)
    if not path.is_file():
        st.error(
            f"File not found: {path}\n\n"
            "Add e.g. `data/s11_glucose.csv` or run: "
            "`python glucose_regression_pipeline.py --self-test`"
        )
        return

    try:
        model, m = _load_model_and_metrics(
            str(path.resolve()), model_name, int(tune_iter), int(rfe_n)
        )
    except Exception as e:
        st.error(f"Could not train model: {e}")
        st.stop()

    r2p = m["r2_pct"]
    n_in = len(model.feature_columns_)

    st.subheader("Model validation (20% holdout, same split each reload)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Accuracy (R2)",
        f"{r2p:.1f}%",
        help="R2 x 100: share of glucose variance explained on the holdout set. "
        f"Target for this app: over {R2_TARGET * 100:.0f}%.",
    )
    c2.metric("Within 20% of true (test)", f"{m['within_20_rel_pct']:.1f}%")
    c3.metric("RMSE (test)", f"{m['rmse']:.1f}")
    c4.metric("MARD (test)", f"{m['mard']:.1f}%")


    st.subheader("Predict")
    if n_in == 1:
        v0 = st.number_input(
            f"{model.feature_columns_[0]}",
            value=-20.0,
            format="%.4f",
        )
        val_tuple = (v0,)
    elif n_in == 2:
        a1, a2 = st.columns(2)
        with a1:
            v0 = st.number_input(
                f"{model.feature_columns_[0]}", value=0.0, format="%.4f", key="v0"
            )
        with a2:
            v1 = st.number_input(
                f"{model.feature_columns_[1]}", value=0.0, format="%.4f", key="v1"
            )
        val_tuple = (v0, v1)
    else:
        st.error("This UI supports 1-2 S-parameter inputs; re-export your CSV.")
        st.stop()

    if st.button("Predict glucose", type="primary"):
        try:
            g = model.predict(*val_tuple)
        except Exception as e:
            st.error(str(e))
            return
        st.metric("Estimated glucose", f"{g:.1f} gm/dL")

    with st.expander("Save model (optional)"):
        p_save = st.text_input("Save joblib path", str(HERE / "data" / "sparam_model.joblib"))
        if st.button("Save current model to disk"):
            try:
                model.save(p_save)
                st.caption(f"Saved to {p_save}")
            except Exception as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
