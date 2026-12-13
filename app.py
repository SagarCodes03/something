"""Streamlit application for predicting house prices using Linear Regression."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.joblib"
DATA_PATH = BASE_DIR / "house_prices.csv"

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

PRESETS = {
    "Custom": None,
    "Starter Home": {"area_sqft": 1100, "bedrooms": 2, "bathrooms": 1, "age_years": 15},
    "Family Home": {"area_sqft": 2400, "bedrooms": 3, "bathrooms": 2, "age_years": 10},
    "Luxury Villa": {"area_sqft": 3800, "bedrooms": 5, "bathrooms": 4, "age_years": 3},
}


@st.cache_resource
def load_model_artifact(path: Path) -> dict:
    return joblib.load(path)


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def main() -> None:
    st.title("🏠 House Price Predictor")
    st.caption(
        "Interactive Linear Regression estimator trained on a synthetic 4-feature housing dataset."
    )

    if not MODEL_PATH.exists():
        st.error(
            f"Model file not found at `{MODEL_PATH}`. "
            "Run `python Experiment13/train_model.py` first."
        )
        st.stop()

    artifact = load_model_artifact(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]
    metrics = artifact["metrics"]
    ranges = artifact["feature_ranges"]

    with st.sidebar:
        st.header("Property Configuration")
        preset_name = st.selectbox("Quick Preset", list(PRESETS.keys()))
        preset = PRESETS[preset_name]

        default_area = preset["area_sqft"] if preset else ranges["area_sqft"]["median"]
        default_beds = preset["bedrooms"] if preset else ranges["bedrooms"]["median"]
        default_baths = preset["bathrooms"] if preset else ranges["bathrooms"]["median"]
        default_age = preset["age_years"] if preset else ranges["age_years"]["median"]

        area_sqft = st.slider(
            "Living Area (sq ft)",
            min_value=400,
            max_value=6000,
            value=default_area,
            step=50,
        )
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            max_value=10,
            value=default_beds,
            step=1,
        )
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            max_value=8,
            value=default_baths,
            step=1,
        )
        age_years = st.slider(
            "House Age (years)",
            min_value=0,
            max_value=80,
            value=default_age,
            step=1,
        )

    user_input = pd.DataFrame(
        [
            {
                "area_sqft": area_sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "age_years": age_years,
            }
        ],
        columns=features,
    )
    predicted_price = max(float(model.predict(user_input)[0]), 0.0)
    rmse = float(metrics["rmse"])
    low_est = max(predicted_price - rmse, 0.0)
    high_est = predicted_price + rmse

    k1, k2, k3 = st.columns(3)
    k1.metric("Predicted House Price", f"${predicted_price:,.2f}")
    k2.metric("Estimated Range (± RMSE)", f"${low_est:,.0f} – ${high_est:,.0f}")
    k3.metric("Price per Sq Ft", f"${predicted_price / area_sqft:,.2f}")

    st.divider()

    chart_col, table_col = st.columns([1.2, 1], gap="large")

    breakdown_rows = [
        {
            "Component": "Base (Intercept)",
            "Input": "—",
            "Contribution": float(model.intercept_),
        }
    ]
    for feature, coef in zip(features, model.coef_):
        val = user_input[feature].iloc[0]
        breakdown_rows.append(
            {
                "Component": feature,
                "Input": str(val),
                "Contribution": float(val * coef),
            }
        )
    breakdown_df = pd.DataFrame(breakdown_rows)

    with chart_col:
        st.subheader("Price Contribution by Component")
        st.bar_chart(
            breakdown_df.set_index("Component")["Contribution"],
            width="stretch",
        )

    with table_col:
        st.subheader("Breakdown Details")
        st.dataframe(
            breakdown_df.style.format({"Contribution": "${:,.2f}"}),
            width="stretch",
            hide_index=True,
        )

    st.divider()

    tab_metrics, tab_data = st.tabs(["Model Performance", "Synthetic Dataset"])

    with tab_metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score (Test)", f"{metrics['r2']:.4f}")
        m2.metric("MAE (Test)", f"${metrics['mae']:,.2f}")
        m3.metric("RMSE (Test)", f"${metrics['rmse']:,.2f}")

        coef_df = pd.DataFrame(
            {
                "Feature": features,
                "Coefficient ($ per unit)": model.coef_,
            }
        )
        st.dataframe(
            coef_df.style.format({"Coefficient ($ per unit)": "${:,.2f}"}),
            width="stretch",
            hide_index=True,
        )

    with tab_data:
        if DATA_PATH.exists():
            df = load_dataset(DATA_PATH)
            st.write(f"Showing first 10 of {len(df)} synthetic records:")
            st.dataframe(df.head(10), width="stretch", hide_index=True)
            st.scatter_chart(df, x="area_sqft", y="price", width="stretch")
        else:
            st.info("Dataset CSV not found.")


if __name__ == "__main__":
    main()
