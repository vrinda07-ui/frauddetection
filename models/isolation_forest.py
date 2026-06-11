import pandas as pd

from sklearn.ensemble import IsolationForest

df = pd.read_csv(
    "data/with_ae_scores.csv"
)

features = [
    "amount",
    "risk_score",
    "ae_score"
]

X = df[features]

model = IsolationForest(
    contamination=0.16,
    random_state=42
)

model.fit(X)

df["iso_score"] = -model.score_samples(X)

df.to_csv(
    "data/with_iso_scores.csv",
    index=False
)

print("Isolation Forest complete.")