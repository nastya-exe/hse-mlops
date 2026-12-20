import pandas as pd
import pytest

from train import create_pipeline


@pytest.fixture
def sample_data():
    X = pd.DataFrame({
        "latitude": [51.50, 51.51, 51.52, 51.53],
        "longitude": [-0.12, -0.13, -0.14, -0.15],
        "accommodates": [2, 4, 2, 6],
        "bathrooms": [1.0, 2.0, 1.0, 2.0],
        "bedrooms": [1, 2, 1, 3],
        "beds": [1, 2, 1, 3],
        "minimum_nights": [2, 3, 1, 4],
        "neighbourhood_cleansed": [
            "Camden", "Westminster", "Camden", "Westminster"
        ],
        "property_type": [
            "Entire rental unit",
            "Entire home",
            "Private room",
            "Entire home"
        ],
        "room_type": [
            "Entire home/apt",
            "Entire home/apt",
            "Private room",
            "Entire home/apt"
        ]
    })

    y = pd.Series([100.0, 200.0, 70.0, 300.0])

    return X, y


@pytest.fixture
def trained_pipeline(sample_data):
    X, y = sample_data

    pipeline = create_pipeline(
        n_estimators=5,
        max_depth=3
    )

    pipeline.fit(X, y)

    return pipeline