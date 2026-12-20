import pickle
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from train import read_s3_csv

load_dotenv()

df = read_s3_csv()
df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

with open("artifacts/model.pkl", "rb") as file:
    pipeline = pickle.load(file)

Path("data").mkdir(exist_ok=True)

samples = {
    "baseline": "2026-06-19",
    "current": "2026-09-17"
}

for name, date in samples.items():
    sample = df[df["snapshot_date"] == date].copy()

    X = sample.drop(
        columns=["listing_id", "snapshot_date", "price"]
    )

    predictions = pipeline.predict(X)

    result = pd.DataFrame({
        "prediction": predictions
    })

    result.to_csv(f"data/{name}.csv", index=False)

    print(f"{name}: {len(result)} predictions")