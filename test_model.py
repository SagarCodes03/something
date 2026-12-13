"""Automated tests for synthetic data generation, linear regression model, and Streamlit app."""

from pathlib import Path
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from generate_data import generate_house_price_data
from train_model import FEATURE_COLUMNS, train_and_save_model


def test_generate_house_price_data():
    df = generate_house_price_data(n_samples=100, seed=42)
    expected_cols = [*FEATURE_COLUMNS, "price"]

    assert list(df.columns) == expected_cols
    assert len(df) == 100
    assert not df.isna().any().any()
    assert (df["price"] > 0).all()
    assert (df["area_sqft"] >= 650).all()


def test_train_and_save_model(tmp_path: Path):
    data_path = tmp_path / "house_prices.csv"
    model_path = tmp_path / "house_price_model.joblib"

    df = generate_house_price_data(n_samples=200, seed=42)
    df.to_csv(data_path, index=False)

    artifact = train_and_save_model(data_path, model_path)

    assert model_path.exists()
    loaded = joblib.load(model_path)
    assert loaded["features"] == FEATURE_COLUMNS
    assert loaded["metrics"]["r2"] > 0.90
    assert loaded["metrics"]["mae"] > 0
    assert loaded["metrics"]["rmse"] > 0

    small_house = pd.DataFrame(
        [{"area_sqft": 1000, "bedrooms": 2, "bathrooms": 1, "age_years": 20}]
    )
    large_house = pd.DataFrame(
        [{"area_sqft": 3000, "bedrooms": 4, "bathrooms": 3, "age_years": 5}]
    )
    small_pred = float(loaded["model"].predict(small_house)[0])
    large_pred = float(loaded["model"].predict(large_house)[0])

    assert small_pred > 0
    assert large_pred > small_pred


def test_streamlit_app_renders():
    app_path = Path(__file__).resolve().parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)

    assert not at.exception
    assert len(at.metric) >= 3
    assert at.metric[0].label == "Predicted House Price"
