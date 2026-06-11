import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("data/final_features.csv")

scaler = MinMaxScaler()

df[["ae_score","iso_score","graph_score"]] = scaler.fit_transform(
    df[["ae_score","iso_score","graph_score"]]
)

df["final_score"] = (
    0.4 * df["ae_score"]
    + 0.4 * df["iso_score"]
    + 0.2 * df["graph_score"]
)

test_df = df.tail(20).copy()

test_df["prediction"] = test_df["final_score"] > 0.5

print(
    test_df[
        [
            "transaction_id",
            "final_score",
            "prediction",
            "is_fraud"
        ]
    ]
)