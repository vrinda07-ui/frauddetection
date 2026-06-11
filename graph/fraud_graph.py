import pandas as pd
import networkx as nx

df = pd.read_csv(
    "data/with_iso_scores.csv"
)

G = nx.Graph()

for _, row in df.iterrows():

    card = f"CARD_{row['card_id']}"
    device = f"DEVICE_{row['device_id']}"
    merchant = f"MERCHANT_{row['merchant_id']}"
    location = f"LOC_{row['location']}"

    G.add_edge(card, device)
    G.add_edge(card, merchant)
    G.add_edge(card, location)

centrality = nx.degree_centrality(G)

graph_scores = []

for _, row in df.iterrows():

    node = f"CARD_{row['card_id']}"

    graph_scores.append(
        centrality.get(node, 0)
    )

df["graph_score"] = graph_scores

df.to_csv(
    "data/final_features.csv",
    index=False
)

print("Graph scores generated.")