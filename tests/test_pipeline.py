import pickle
import numpy as np


def test_pipeline_predictions(sample_data, trained_pipeline):
    X, y = sample_data

    sample = X.copy()

    sample.loc[0, "bathrooms"] = np.nan
    sample.loc[1, "neighbourhood_cleansed"] = "Unknown district"

    transformed = trained_pipeline.named_steps[
        "preprocessor"
    ].transform(sample)

    predictions = trained_pipeline.predict(sample)

    assert transformed.shape[0] == len(sample)
    assert np.isfinite(transformed).all()
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()


def test_saved_pipeline(sample_data, trained_pipeline, tmp_path):
    X, y = sample_data

    path = tmp_path / "model.pkl"

    with path.open("wb") as file:
        pickle.dump(trained_pipeline, file)

    with path.open("rb") as file:
        loaded_pipeline = pickle.load(file)

    assert path.is_file()

    np.testing.assert_allclose(
        trained_pipeline.predict(X),
        loaded_pipeline.predict(X)
    )