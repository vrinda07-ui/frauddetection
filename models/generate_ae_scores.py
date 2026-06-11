import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model

df = pd.read_csv("data/transactions.csv")

scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")

categorical_cols = [
    "currency",
    "merchant_category",
    "location",
    "device_id",
    "channel"
]

for col in categorical_cols:
    df[col] = encoders[col].transform(
        df[col].astype(str)
    )

features = [
    "amount",
    "currency",
    "merchant_category",
    "location",
    "device_id",
    "channel",
    "risk_score"
]

X = scaler.transform(df[features])

model = load_model("models/autoencoder.keras")

pred = model.predict(X)

mse = np.mean(
    np.square(X - pred),
    axis=1
)

df["ae_score"] = mse

df.to_csv(
    "data/with_ae_scores.csv",
    index=False
)

print(df[["transaction_id",
          "ae_score"]].head())