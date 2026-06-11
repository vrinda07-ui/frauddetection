import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv(
    "data/final_features.csv"
)

scaler = MinMaxScaler()

df[
    [
        "ae_score",
        "iso_score",
        "graph_score"
    ]
] = scaler.fit_transform(
    df[
        [
            "ae_score",
            "iso_score",
            "graph_score"
        ]
    ]
)

df["final_score"] = (
    0.4 * df["ae_score"]
    + 0.4 * df["iso_score"]
    + 0.2 * df["graph_score"]
)

def fraud_decision(score):

    if score >= 0.75:
        return "DECLINE"

    elif score >= 0.50:
        return "ESCALATE"

    else:
        return "ACCEPT"


df["decision"] = df["final_score"].apply(
    fraud_decision
)

top = df.sort_values(
    "final_score",
    ascending=False
)

print(
    top[
        [
            "transaction_id",
            "card_id",
            "final_score",
            "decision",
            "is_fraud"
        ]
    ].head(20)
)

print("\nDecision Summary\n")

print(
    df["decision"].value_counts()
)