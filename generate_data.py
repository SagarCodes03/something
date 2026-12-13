"""Generate a synthetic house price dataset with 4 features."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_house_price_data(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset for house price prediction."""
    rng = np.random.default_rng(seed)

    area_sqft = rng.integers(650, 4200, size=n_samples)
    bedrooms = np.clip(
        np.round(area_sqft / 750 + rng.normal(0, 0.6, size=n_samples)).astype(int),
        1,
        6,
    )
    bathrooms = np.clip(
        np.round(bedrooms * 0.75 + rng.normal(0, 0.4, size=n_samples)).astype(int),
        1,
        5,
    )
    age_years = rng.integers(0, 51, size=n_samples)

    # Linear price relationship + realistic Gaussian noise
    noise = rng.normal(0, 12000, size=n_samples)
    price = (
        50000
        + 150 * area_sqft
        + 18000 * bedrooms
        + 12000 * bathrooms
        - 1200 * age_years
        + noise
    )
    price = np.maximum(price, 60000).round(2)

    return pd.DataFrame(
        {
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age_years,
            "price": price,
        }
    )


def main() -> None:
    output_path = Path(__file__).resolve().parent / "house_prices.csv"
    df = generate_house_price_data()
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    print(df.head())


if __name__ == "__main__":
    main()
