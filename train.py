import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
import numpy as np

from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def read_s3_csv():
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name=os.environ["AWS_DEFAULT_REGION"]
    )

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"]
    )

    return pd.read_csv(response["Body"], dtype={"listing_id": str})


def main():
    load_dotenv()

    df = read_s3_csv()
    print("Размер данных:", df.shape)

    X = df.drop(columns=["listing_id", "snapshot_date", "price"])
    y = df["price"]

    numeric_features = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights"
    ]

    categorical_features = [
        "neighbourhood_cleansed",
        "property_type",
        "room_type"
    ]

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    train = df[df["snapshot_date"] == "2026-03-21"]
    val = df[df["snapshot_date"] == "2026-06-19"]
    test = df[df["snapshot_date"] == "2026-09-17"]

    drop_cols = ["listing_id", "snapshot_date", "price"]

    X_train = train.drop(columns=drop_cols)
    y_train = train["price"]

    X_val = val.drop(columns=drop_cols)
    y_val = val["price"]

    X_test = test.drop(columns=drop_cols)
    y_test = test["price"]

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_features)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.4f}")

    model_path = Path("artifacts/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()