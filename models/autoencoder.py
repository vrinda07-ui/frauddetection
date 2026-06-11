import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model


def preprocess(df):

    df = df.copy()

    categorical_cols = [
        "currency",
        "merchant_category",
        "location",
        "device_id",
        "channel"
    ]

    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    features = [
        "amount",
        "currency",
        "merchant_category",
        "location",
        "device_id",
        "channel",
        "risk_score"
    ]

    scaler = MinMaxScaler()

    X = scaler.fit_transform(df[features])

    return X, scaler, encoders


def build_autoencoder(input_dim):

    input_layer = Input(shape=(input_dim,))

    encoded = Dense(32, activation="relu")(input_layer)
    encoded = Dense(16, activation="relu")(encoded)
    bottleneck = Dense(8, activation="relu")(encoded)

    decoded = Dense(16, activation="relu")(bottleneck)
    decoded = Dense(32, activation="relu")(decoded)

    output_layer = Dense(input_dim,
                         activation="sigmoid")(decoded)

    model = Model(input_layer, output_layer)

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


df = pd.read_csv("data/transactions.csv")

# fit encoders on full dataset
X_all, scaler, encoders = preprocess(df)

# train AE only on normal rows
normal_df = df[df["is_fraud"] == False]

normal_encoded = normal_df.copy()

for col in [
    "currency",
    "merchant_category",
    "location",
    "device_id",
    "channel"
]:
    normal_encoded[col] = encoders[col].transform(
        normal_encoded[col].astype(str)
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

X_train = scaler.transform(
    normal_encoded[features]
)

model = build_autoencoder(X_train.shape[1])

model.fit(
    X_train,
    X_train,
    epochs=30,
    batch_size=16,
    validation_split=0.2
)

joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoders, "models/encoders.pkl")

model.save("models/autoencoder.keras")

print("Autoencoder saved.")