"""Train and evaluate a Linear Regression model for house price prediction."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["area_sqft", "bedrooms", "bathrooms", "age_years"]
TARGET_COLUMN = "price"


def train_and_save_model(data_path: Path, model_path: Path) -> dict:
    """Load dataset, train LinearRegression, evaluate, and save artifact."""
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    artifact = {
        "model": model,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
        "feature_ranges": {
            col: {
                "min": int(df[col].min()),
                "max": int(df[col].max()),
                "median": int(df[col].median()),
            }
            for col in FEATURE_COLUMNS
        },
    }
    joblib.dump(artifact, model_path)
    return artifact


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "house_prices.csv"
    model_path = base_dir / "house_price_model.joblib"

    artifact = train_and_save_model(data_path, model_path)
    model = artifact["model"]
    metrics = artifact["metrics"]

    print(f"Model saved to {model_path}")
    print(f"Train rows: {metrics['train_rows']} | Test rows: {metrics['test_rows']}")
    print(f"MAE:  ${metrics['mae']:,.2f}")
    print(f"RMSE: ${metrics['rmse']:,.2f}")
    print(f"R2:   {metrics['r2']:.4f}")
    print(f"Intercept: {model.intercept_:,.2f}")
    for name, coef in zip(FEATURE_COLUMNS, model.coef_):
        print(f"  {name}: {coef:,.2f}")


if __name__ == "__main__":
    main()
